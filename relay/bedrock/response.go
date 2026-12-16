package bedrock

import (
	"errors"
	"math"
	"strconv"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/gin-gonic/gin"
)

// Response is scoped to one relay attempt. Validate the converted Messages
// payload, so native Claude, AWS and translated streams obey the same rules.
type Response struct {
	model                   string
	stream                  bool
	started, stopping, done bool
	blocks                  map[int]string
	signed                  map[int]bool
	signatures              map[string]bool
	next                    int
	err                     error
	iterations              *dto.ClaudeUsage
}

const responseKey = "bedrock.messages.response"

func Begin(c *gin.Context, model string, stream bool) *Response {
	r := &Response{
		model: modelID(model), stream: stream,
		blocks: make(map[int]string), signed: make(map[int]bool),
		signatures: make(map[string]bool),
	}
	c.Set(responseKey, r)
	return r
}

func Current(c *gin.Context) *Response {
	if c == nil {
		return nil
	}
	v, _ := c.Get(responseKey)
	r, _ := v.(*Response)
	return r
}

func End(c *gin.Context) {
	c.Set(responseKey, nil)
}

// Check is called before writing a complete JSON body or a single SSE event.
// Errors stay latched because some upstream converters ignore write errors.
func (r *Response) Check(event string, data []byte) error {
	if r.err != nil {
		return r.err
	}
	if !ojson.ValidBytes(data) {
		r.err = errors.New("invalid Messages JSON")
		return r.err
	}
	obj := ojson.GetBytesNoCopy(data, "@this")
	if r.done || (event != "") != r.stream {
		r.err = errors.New("unexpected Messages response format")
	} else if r.stream {
		r.err = r.event(event, obj)
	} else {
		r.err = r.message(obj)
		r.done = r.err == nil
	}
	return r.err
}

func (r *Response) message(obj ojson.Result) error {
	if obj.Get("type").Str != "message" || obj.Get("role").Str != "assistant" || obj.Get("id").Str == "" || !obj.Get("content").IsArray() {
		return errors.New("invalid assistant message")
	}
	if modelID(obj.Get("model").Str) != r.model {
		return errors.New("response model does not match the selected model")
	}
	for _, block := range obj.Get("content").Array() {
		if block.Get("type").Str == "" {
			return errors.New("missing response block type")
		}
		if block.Get("type").Str == "thinking" {
			if err := r.signature(block.Get("signature").Str); err != nil {
				return err
			}
		}
	}
	if !r.stream && obj.Get("stop_reason").Str == "" {
		return errors.New("missing stop_reason")
	}
	return r.usage(obj.Get("usage"), true)
}

func (r *Response) signature(value string) error {
	if value == "" || r.signatures[value] {
		return errors.New("missing or repeated response signature")
	}
	r.signatures[value] = true
	return nil
}

func (r *Response) event(event string, obj ojson.Result) error {
	if obj.Get("type").Str != event {
		return errors.New("mismatched SSE event type")
	}
	switch event {
	case "error":
		r.done = true
		return nil
	case "ping":
		return nil
	case "message_start":
		if r.started {
			return errors.New("duplicate message_start")
		}
		r.started = true
		return r.message(obj.Get("message"))
	}
	if !r.started {
		return errors.New("expected message_start")
	}
	if event == "message_stop" && r.stopping {
		r.done = true
		return nil
	}
	if r.stopping {
		return errors.New("expected message_stop")
	}
	if event == "message_delta" {
		if len(r.blocks) != 0 || obj.Get("delta.stop_reason").Str == "" {
			return errors.New("invalid message_delta")
		}
		r.stopping = true
		return r.usage(obj.Get("usage"), false)
	}
	index, err := strconv.Atoi(obj.Get("index").Raw)
	if err != nil || index < 0 {
		return errors.New("invalid content block index")
	}
	if event == "content_block_start" {
		kind := obj.Get("content_block.type").Str
		if index != r.next || kind == "" {
			return errors.New("invalid content_block_start")
		}
		r.blocks[index] = kind
		r.next++
		return nil
	}
	kind, open := r.blocks[index]
	if !open {
		return errors.New("content block is not open")
	}
	if event == "content_block_stop" {
		if kind == "thinking" && !r.signed[index] {
			return errors.New("missing thinking signature")
		}
		delete(r.signed, index)
		delete(r.blocks, index)
		return nil
	}
	if event != "content_block_delta" {
		return errors.New("unexpected stream event")
	}
	switch obj.Get("delta.type").Str {
	case "signature_delta":
		if kind == "thinking" || kind == "compaction" {
			r.signed[index] = true
			return r.signature(obj.Get("delta.signature").Str)
		}
	case "text_delta", "citations_delta":
		if kind == "text" {
			return nil
		}
	case "thinking_delta":
		if kind == "thinking" {
			return nil
		}
	case "input_json_delta":
		if kind == "tool_use" || kind == "server_tool_use" {
			return nil
		}
	case "compaction_delta":
		if kind == "compaction" {
			return nil
		}
	}
	return errors.New("delta does not match content block")
}

func (r *Response) usage(obj ojson.Result, inputRequired bool) error {
	if !obj.IsObject() || !obj.Get("output_tokens").Exists() || inputRequired && !obj.Get("input_tokens").Exists() {
		return errors.New("missing Messages usage")
	}
	for _, key := range []string{"input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "cache_creation.ephemeral_5m_input_tokens", "cache_creation.ephemeral_1h_input_tokens"} {
		if n := obj.Get(key); n.Exists() {
			if _, err := strconv.ParseUint(n.Raw, 10, 31); err != nil {
				return errors.New("invalid Messages token count")
			}
		}
	}
	// When present, iterations is the full breakdown, not a delta to add to
	// the top-level counts. Only use the final cumulative report.
	iterations := obj.Get("iterations")
	if !iterations.Exists() {
		return nil
	}
	if !iterations.IsArray() || len(iterations.Array()) == 0 {
		return errors.New("invalid Messages usage iterations")
	}
	totals := &dto.ClaudeUsage{CacheCreation: &dto.ClaudeCacheCreationUsage{}}
	counts := map[string]*int{
		"input_tokens":                             &totals.InputTokens,
		"output_tokens":                            &totals.OutputTokens,
		"cache_read_input_tokens":                  &totals.CacheReadInputTokens,
		"cache_creation_input_tokens":              &totals.CacheCreationInputTokens,
		"cache_creation.ephemeral_5m_input_tokens": &totals.CacheCreation.Ephemeral5mInputTokens,
		"cache_creation.ephemeral_1h_input_tokens": &totals.CacheCreation.Ephemeral1hInputTokens,
	}
	compaction := false
	for _, part := range iterations.Array() {
		compaction = compaction || part.Get("type").Str == "compaction"
		if !part.Get("input_tokens").Exists() || !part.Get("output_tokens").Exists() {
			return errors.New("missing iteration token count")
		}
		for key, total := range counts {
			n := part.Get(key)
			if !n.Exists() {
				continue
			}
			v, err := strconv.ParseUint(n.Raw, 10, 31)
			if err != nil || int(v) > math.MaxInt32-*total {
				return errors.New("invalid iteration token count")
			}
			*total += int(v)
		}
	}
	if compaction {
		if totals.InputTokens < int(obj.Get("input_tokens").Int()) || totals.OutputTokens < int(obj.Get("output_tokens").Int()) {
			return errors.New("incomplete compaction usage")
		}
		r.iterations = totals
	}
	return nil
}

func (r *Response) Finish(usage *dto.Usage) error {
	if r.err != nil {
		return r.err
	}
	if !r.done {
		return errors.New("incomplete Bedrock Messages response")
	}
	if u := r.iterations; u != nil {
		usage.PromptTokens = u.InputTokens
		usage.CompletionTokens = u.OutputTokens
		usage.TotalTokens = u.InputTokens + u.OutputTokens
		usage.PromptTokensDetails.CachedTokens = u.CacheReadInputTokens
		usage.PromptTokensDetails.CachedCreationTokens = u.CacheCreationInputTokens
		usage.ClaudeCacheCreation5mTokens = u.GetCacheCreation5mTokens()
		usage.ClaudeCacheCreation1hTokens = u.GetCacheCreation1hTokens()
		usage.BillingUsage = dto.NewClaudeMessagesBillingUsage(u)
	}
	return nil
}
