package bedrock

import (
	"errors"
	"math"
	"strconv"
	"strings"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/gin-gonic/gin"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

// Response is scoped to one relay attempt. Validate the converted Messages
// payload, so native Claude, AWS and translated streams obey the same rules.
type Response struct {
	observations
	collect                 *localStream
	cache                   *prefixCache
	local                   *localRequest
	Buffered                []byte
	rules                   *requestRules
	model                   string
	publicModel             string
	pool                    string
	stream                  bool
	started, stopping, done bool
	blocks                  map[int]*streamBlock
	structuredText          strings.Builder
	compactionSeen          bool
	toolCalled              bool
	toolUseIDs              []string
	retryStandardTools      bool
	pendingStart            string
	executionID             string
	signatures              map[string]bool
	next                    int
	err                     error
	iterations              *dto.ClaudeUsage
}

type streamBlock struct {
	kind   string
	signed bool
	strict *jsonschema.Schema
	input  strings.Builder
}

const responseKey = "bedrock.messages.response"

var (
	errMissingTool      = errors.New("upstream did not supply a required tool call")
	errEmptyMessage     = errors.New("empty stream ended without message_delta")
	errEmptyGuardedTurn = errors.New("upstream returned an empty turn without a tool call or safeguard results")
)

func Begin(c *gin.Context, model string, stream bool) *Response {
	value, _ := c.Get("bedrock.validated")
	rules, _ := value.(*requestRules)
	r := &Response{
		rules: rules, model: modelID(model), stream: stream,
		publicModel: modelID(model),
		blocks:      make(map[int]*streamBlock), signatures: make(map[string]bool),
	}
	c.Set(responseKey, r)
	return r
}

// SetPublicModel sets the model ID written into responses. Callers pass the
// model the client requested; registered aliases resolve to their canonical ID.
func (r *Response) SetPublicModel(name string) {
	if r == nil {
		return
	}
	if model := PublicModelName(name); model != "" {
		r.publicModel = model
	}
}

// SetPool records the upstream pool serving the request. It scopes the
// estimate calibration factors; an empty pool has no calibration.
func (r *Response) SetPool(pool string) {
	if r == nil {
		return
	}
	r.pool = strings.TrimSpace(pool)
}

// Keep the prepared local tool permissions and the request's cache scope.
// Only the native attempt can fall back to ordinary streaming tools.
func (r *Response) BeginToolFallback(c *gin.Context, req *dto.ClaudeRequest) *dto.ClaudeRequest {
	next := Begin(c, r.model, r.stream)
	next.local, next.cache = r.local, r.cache
	next.scope, next.start = r.scope, r.start
	if r.retryStandardTools && !r.SafeguardsRequested() {
		next.collect = r.collect
		return next.ClientTools(req)
	}
	return nil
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
	if r.err == nil {
		r.observeEvent(event, obj)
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
		if _, err := r.block(block); err != nil {
			return err
		}
		r.next++
	}
	if err := r.usage(obj.Get("usage"), true); err != nil {
		return err
	}
	if !r.stream {
		return r.stop(obj)
	}
	return nil
}

func (r *Response) block(block ojson.Result) (*streamBlock, error) {
	b := &streamBlock{kind: block.Get("type").Str}
	switch b.kind {
	case "text":
		if block.Get("text").Type != ojson.String {
			return nil, errors.New("invalid response text")
		}
		if r.rules != nil {
			if r.rules.format != nil {
				r.structuredText.WriteString(block.Get("text").Str)
			}
			if citations := block.Get("citations"); citations.IsArray() {
				for _, citation := range citations.Array() {
					if err := r.rules.citation(citation); err != nil {
						return nil, err
					}
				}
			}
		}
	case "thinking":
		sig := block.Get("signature").Str
		if !r.stream || sig != "" {
			if err := r.signature(sig); err != nil {
				return nil, err
			}
			b.signed = true
		}
	case "redacted_thinking":
		if block.Get("data").Str == "" {
			return nil, errors.New("missing redacted thinking data")
		}
	case "tool_use", "server_tool_use":
		name := block.Get("name").Str
		if name == "" || block.Get("id").Str == "" || !block.Get("input").IsObject() {
			return nil, errors.New("invalid response tool use")
		}
		if b.kind == "tool_use" {
			r.toolUseIDs = append(r.toolUseIDs, block.Get("id").Str)
		}
		if b.kind == "server_tool_use" && name == "bash_code_execution" {
			if r.rules == nil || !r.rules.codeExecution || r.local == nil || !r.local.available("code_execution") || r.executionID != "" {
				return nil, errors.New("unexpected local execution")
			}
			r.executionID = block.Get("id").Str
			break
		}
		if l := r.local; l != nil && (l.nonce == "" || !l.available(name)) {
			return nil, errors.New("unavailable tool requested by upstream")
		}
		if r.rules != nil {
			if b.kind == "server_tool_use" && (!r.rules.toolSearch || !strings.HasPrefix(name, "tool_search_tool_")) {
				return nil, errors.New("unexpected server tool")
			}
			if b.kind == "tool_use" && (r.rules.fineToolStreaming || r.rules.guarded) && r.rules.requiredTool != "" {
				required := r.rules.requiredTool
				if _, ok := r.rules.tools[name]; !ok || (required != "*" && name != required) {
					return nil, errors.New("upstream tool call does not match tool_choice")
				}
				r.toolCalled = true
			}
			b.strict = r.rules.strict[name]
			if b.strict != nil && !r.stream {
				if err := validateValue(b.strict, block.Get("input").Raw); err != nil {
					return nil, err
				}
			}
		}
	case "bash_code_execution_tool_result":
		if r.executionID == "" || block.Get("tool_use_id").Str != r.executionID {
			return nil, errors.New("unmatched local execution result")
		}
		r.executionID = ""
	case "tool_search_tool_result":
		if r.rules == nil || !r.rules.toolSearch || block.Get("tool_use_id").Str == "" {
			return nil, errors.New("unexpected tool search result")
		}
	case "compaction":
		r.compactionSeen = true
		if r.rules != nil {
			if !r.rules.compactEdit && !r.rules.explicitCompaction {
				return nil, errors.New("unexpected compaction")
			}
			if r.rules.explicitCompaction && (block.Get("signature").Str == "" || block.Get("content").Str == "") {
				return nil, errors.New("expected complete signed compaction block")
			}
		}
	default:
		return nil, errors.New("unsupported response block type")
	}
	return b, nil
}

func validateValue(schema *jsonschema.Schema, raw string) error {
	var value any
	if common.UnmarshalJsonStr(raw, &value) != nil || schema.Validate(value) != nil {
		return errors.New("response does not match the requested JSON schema")
	}
	return nil
}

func (r *Response) stop(final ojson.Result) error {
	reason := final.Get("stop_reason").Str
	if r.executionID != "" {
		return errors.New("missing local execution result")
	}
	if reason == "" {
		return errors.New("missing stop_reason")
	}
	if r.rules == nil {
		return nil
	}
	if r.rules.guardedToolTurn && reason == "end_turn" && r.next == 0 {
		// An explicit review or stop detail is authoritative, even without
		// a tool block. Never resubmit a decision for another evaluation.
		results := final.Get("safeguard_results")
		if final.Get("stop_details").Type != ojson.Null {
			return nil
		}
		if results.Exists() {
			if !results.IsArray() {
				return errors.New("invalid safeguard_results")
			}
			if len(results.Array()) > 0 {
				if !validSafeguardResults(results, nil) {
					return errors.New("safeguard_results missing evaluated tool outcome")
				}
				return nil
			}
		}
		if r.rules.requiredTool == "" && r.stream && r.Buffered == nil && results.IsArray() {
			return errEmptyGuardedTurn
		}
	}
	if r.rules.guarded && len(r.toolUseIDs) > 0 && (reason == "tool_use" || reason == "end_turn") {
		// A guarded turn that actually produced tool calls must carry a
		// completed review with an evaluated outcome for every call.
		results := final.Get("safeguard_results")
		if !results.Exists() || !results.IsArray() || !validSafeguardResults(results, r.toolUseIDs) {
			return errors.New("safeguard_results missing evaluated tool outcome")
		}
	}
	if (r.rules.fineToolStreaming || r.rules.guarded) && r.rules.requiredTool != "" && (reason == "end_turn" || reason == "tool_use") {
		if !r.toolCalled {
			if reason == "end_turn" && r.next == 0 {
				return errMissingTool
			}
			return errors.New("missing required tool block in upstream response")
		}
		if reason != "tool_use" {
			return errors.New("expected tool_use stop_reason for a required tool call")
		}
	}
	if r.rules.explicitCompaction && reason != "refusal" && reason != "max_tokens" && (reason != "compaction" || !r.compactionSeen || r.next != 1) {
		return errors.New("expected a single signed compaction result")
	}
	if reason == "end_turn" && r.rules.format != nil {
		return validateValue(r.rules.format, r.structuredText.String())
	}
	return nil
}

// validSafeguardResults reports whether a non-empty review actually evaluated a
// tool call. Presence or a non-empty array alone is not a completed review: at
// least one status.tool_uses entry must be an evaluated outcome with a result.
func validSafeguardResults(results ojson.Result, requiredToolUses []string) bool {
	if !results.IsArray() {
		return false
	}
	evaluated := make(map[string]bool)
	for _, item := range results.Array() {
		if item.Get("status.type").Str != "completed" {
			continue
		}
		uses := item.Get("status.tool_uses")
		if !uses.IsObject() {
			continue
		}
		for id, use := range uses.Map() {
			if use.Get("type").Str == "evaluated" && use.Get("outcome").Str != "" {
				evaluated[id] = true
			}
		}
	}
	if len(evaluated) == 0 {
		return false
	}
	for _, id := range requiredToolUses {
		if !evaluated[id] {
			return false
		}
	}
	return true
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
	if event == "message_stop" && r.next == 0 {
		return errEmptyMessage
	}
	if r.stopping {
		return errors.New("expected message_stop")
	}
	if event == "message_delta" {
		if len(r.blocks) != 0 || obj.Get("delta.stop_reason").Str == "" {
			return errors.New("invalid message_delta")
		}
		if err := r.usage(obj.Get("usage"), false); err != nil {
			return err
		}
		if err := r.stop(obj.Get("delta")); err != nil {
			return err
		}
		r.stopping = true
		return nil
	}
	index, err := strconv.Atoi(obj.Get("index").Raw)
	if err != nil || index < 0 {
		return errors.New("invalid content block index")
	}
	if event == "content_block_start" {
		if index != r.next {
			return errors.New("invalid content_block_start")
		}
		block, err := r.block(obj.Get("content_block"))
		if err != nil {
			return err
		}
		r.blocks[index] = block
		r.next++
		return nil
	}
	block, open := r.blocks[index]
	if !open {
		return errors.New("content block is not open")
	}
	kind := block.kind
	if event == "content_block_stop" {
		if kind == "thinking" && !block.signed {
			return errors.New("missing thinking signature")
		}
		if block.strict != nil {
			raw := block.input.String()
			if raw == "" {
				raw = "{}"
			}
			if err := validateValue(block.strict, raw); err != nil {
				return err
			}
		}
		delete(r.blocks, index)
		return nil
	}
	if event != "content_block_delta" {
		return errors.New("unexpected stream event")
	}
	if kind == "compaction" && r.rules != nil && r.rules.explicitCompaction {
		return errors.New("explicit compaction cannot contain deltas")
	}
	switch obj.Get("delta.type").Str {
	case "signature_delta":
		if kind == "thinking" || kind == "compaction" {
			block.signed = true
			return r.signature(obj.Get("delta.signature").Str)
		}
	case "text_delta":
		if kind == "text" && obj.Get("delta.text").Type == ojson.String {
			if r.rules != nil && r.rules.format != nil {
				r.structuredText.WriteString(obj.Get("delta.text").Str)
				if r.structuredText.Len() > 8<<20 {
					return errors.New("structured response exceeds validation limit")
				}
			}
			return nil
		}
	case "citations_delta":
		if kind == "text" && r.rules != nil {
			return r.rules.citation(obj.Get("delta.citation"))
		}
	case "thinking_delta":
		if kind == "thinking" {
			return nil
		}
	case "input_json_delta":
		if kind == "tool_use" || kind == "server_tool_use" {
			part := obj.Get("delta.partial_json")
			if part.Type != ojson.String {
				return errors.New("tool input fragment must be a string")
			}
			r.fragments++
			// A single fragment need not be valid JSON. Only strict tools
			// promise schema-conforming input once the block closes.
			if block.strict != nil {
				block.input.WriteString(part.Str)
				if block.input.Len() > 8<<20 {
					return errors.New("tool input exceeds validation limit")
				}
			}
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
	if v := obj.Get("input_tokens"); v.Exists() {
		r.input = v.Int()
	}
	if v := obj.Get("cache_read_input_tokens"); v.Exists() {
		r.read = v.Int()
	}
	if obj.Get("cache_creation_input_tokens").Exists() || obj.Get("cache_creation").IsObject() {
		r.written = cacheWrites(obj)
	}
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
		if usage == nil {
			return errors.New("missing compaction usage")
		}
		r.input, r.read, r.written = int64(u.InputTokens), int64(u.CacheReadInputTokens), int64(u.CacheCreationInputTokens)
		r.output = int64(u.OutputTokens)
		if r.local != nil && r.local.summary {
			// The iteration is a local presentation of the original usage.
			// Retain the upstream adaptor's billing units and semantics.
			r.record()
			return nil
		}
		usage.PromptTokens = u.InputTokens
		usage.CompletionTokens = u.OutputTokens
		usage.TotalTokens = u.InputTokens + u.OutputTokens
		usage.PromptTokensDetails.CachedTokens = u.CacheReadInputTokens
		usage.PromptTokensDetails.CachedCreationTokens = u.CacheCreationInputTokens
		usage.ClaudeCacheCreation5mTokens = u.GetCacheCreation5mTokens()
		usage.ClaudeCacheCreation1hTokens = u.GetCacheCreation1hTokens()
		usage.BillingUsage = dto.NewClaudeMessagesBillingUsage(u)
	}
	if usage != nil {
		if usage.CompletionTokens > 0 {
			r.output = int64(usage.CompletionTokens)
		} else {
			r.output = int64(usage.OutputTokens)
		}
	}
	r.record()
	return nil
}
