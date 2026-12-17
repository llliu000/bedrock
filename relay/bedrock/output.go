package bedrock

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
)

var sourceMarker = regexp.MustCompile(`\[\[source:([0-9]{1,8})\]\]`)

// Normalize processes a complete response before writing any downstream
// bytes. Keep the upstream usage used by the adaptor separate from the wire.
func (r *Response) Normalize(data []byte) []byte {
	if r.local == nil {
		if r.stream {
			return r.bufferMessage(data)
		}
		return data
	}
	var msg object
	if err := common.Unmarshal(data, &msg); err != nil {
		r.err = errors.New("invalid upstream message")
		return nil
	}
	if r.err != nil {
		return nil
	}
	for _, raw := range asBlocks(msg["content"]) {
		block, _ := raw.(object)
		if block["type"] == "thinking" {
			if sig, _ := block["signature"].(string); sig != "" {
				if r.err = r.signature(sig); r.err != nil {
					return nil
				}
			}
		}
	}
	if r.err = r.local.answer(msg); r.err != nil {
		if r.err == errMissingTool && r.CanRecoverTool() {
			// Only retry a valid assistant response. A malformed response,
			// mismatched model or invalid usage is a protocol error.
			source := Response{model: r.model, signatures: make(map[string]bool)}
			if err := source.Check("", data); err != nil {
				r.err = err
			}
		}
		return nil
	}
	if r.rules.format != nil && msg["stop_reason"] == "end_turn" {
		for _, raw := range asBlocks(msg["content"]) {
			b, _ := raw.(object)
			if b["type"] == "text" {
				s, _ := b["text"].(string)
				b["text"] = jsonText(s)
			}
		}
	}
	if r.rules.betas["thinking-binding-controls-2026-08-01"] {
		msg["input_transformations"] = append([]object{}, r.local.dropped...)
	}
	data, r.err = common.Marshal(msg)
	if r.err != nil {
		return nil
	}
	if r.stream {
		return r.bufferMessage(data)
	}
	return data
}

func (r *Response) bufferMessage(data []byte) []byte {
	preview := Response{model: r.model, rules: r.rules, local: r.local, signatures: map[string]bool{}}
	if r.err = preview.Check("", data); r.err == nil {
		r.Buffered = data
	}
	return nil
}

// Accept one complete fenced JSON value. Never extract a substring from
// prose, guess missing fields or bypass validation of the resulting object.
func jsonText(s string) string {
	open, body, ok := strings.Cut(strings.TrimSpace(s), "\n")
	if !ok || (strings.TrimSpace(open) != "```json" && strings.TrimSpace(open) != "```") {
		return s
	}
	if value, ok := strings.CutSuffix(body, "```"); ok {
		return strings.TrimSpace(value)
	}
	return s
}

func (l *localRequest) answer(msg object) error {
	blocks := asBlocks(msg["content"])
	var text strings.Builder
	hasThinking := false
	for _, item := range blocks {
		b, _ := item.(object)
		if b["type"] == "text" {
			value, _ := b["text"].(string)
			text.WriteString(value)
		}
		if b["type"] == "thinking" {
			hasThinking = true
			value, _ := b["thinking"].(string)
			if l.omitThinking {
				value = ""
				b["thinking"] = value
			}
			b["signature"] = l.sign("thinking", l.prefix, value)
		}
	}
	if l.summary {
		if msg["stop_reason"] == "refusal" || msg["stop_reason"] == "max_tokens" {
			msg["content"] = []any{}
			return nil
		}
		if text.Len() == 0 || msg["stop_reason"] != "end_turn" {
			return errors.New("missing compaction summary")
		}
		b := object{"type": "compaction", "content": text.String()}
		if l.explicit {
			if len(l.changes) > 0 {
				b["tool_changes"] = l.changes
			}
			payload, err := common.Marshal([]any{b["content"], b["tool_changes"]})
			if err != nil {
				return err
			}
			b["signature"] = l.sign("compaction", "", string(payload))
		}
		msg["content"] = []object{b}
		msg["stop_reason"] = "compaction"
		// Only the display changes. The provider's original usage stays on
		// the adaptor and is settled exactly once.
		if usage, ok := msg["usage"].(object); ok {
			usage["type"] = "compaction"
			msg["usage"] = object{"input_tokens": 0, "output_tokens": 0, "iterations": []object{usage}}
		}
		return nil
	}
	if len(l.applied) > 0 {
		msg["context_management"] = object{"applied_edits": l.applied}
	}
	if l.nonce != "" && msg["stop_reason"] == "end_turn" {
		var call object
		if common.UnmarshalJsonStr(jsonText(text.String()), &call) == nil {
			token, _ := call["call"].(string)
			name, _ := call["name"].(string)
			input, _ := call["input"].(object)
			// Some text-only adaptors put the search name in "call". This
			// fallback is restricted to the local index, never a web call.
			if l.search != "" && l.available(l.search) && (token == l.search || token == "search_web" && l.definitions[token] == nil) && input != nil && (input["query"] != nil || input["pattern"] != nil) {
				if len(l.discovery) > 0 {
					blocks = nil
					msg["stop_reason"] = "pause_turn"
				} else {
					name, token = l.search, l.nonce
					if l.search == "tool_search_tool_regex" && input["pattern"] == nil {
						query, _ := input["query"].(string)
						if terms := searchTerms(query); len(terms) > 0 {
							input = object{"pattern": "(?i)(" + strings.Join(terms, "|") + ")"}
						}
					}
				}
			}
			if token == l.nonce && msg["stop_reason"] == "end_turn" {
				blocks = []any{object{"type": "tool_use", "name": name, "input": input, "id": "toolu_" + common.GetUUID()}}
				hasThinking = false
				msg["stop_reason"] = "tool_use"
			}
		}
	}
	var out []any
	if l.compact != "" {
		out = append(out, object{"type": "compaction", "content": l.compact})
	}
	var summary string
	if l.explain && msg["stop_reason"] == "end_turn" {
		var reply struct {
			Summary string `json:"public_summary"`
			Answer  string `json:"answer"`
		}
		if common.UnmarshalJsonStr(jsonText(text.String()), &reply) == nil && reply.Answer != "" && reply.Summary != "" {
			summary = reply.Summary
			var keep []any
			for _, item := range blocks {
				block, _ := item.(object)
				if block["type"] != "text" {
					keep = append(keep, item)
				}
			}
			blocks = append(keep, object{"type": "text", "text": reply.Answer})
		}
	}
	if l.thinking && !hasThinking && len(blocks) > 0 && msg["stop_reason"] != "refusal" {
		out = append(out, object{"type": "thinking", "thinking": summary, "signature": l.sign("thinking", l.prefix, summary)})
	}
	out = append(out, l.discovery...)
	called := len(l.discovery) > 0 && l.forced == "*"
	for _, item := range blocks {
		b, ok := item.(object)
		if !ok {
			return errors.New("invalid message content")
		}
		switch b["type"] {
		case "tool_use", "server_tool_use":
			name, _ := b["name"].(string)
			input, valid := b["input"].(object)
			id, _ := b["id"].(string)
			if l.nonce == "" || !valid || id == "" || !l.available(name) || l.forced != "" && l.forced != "*" && l.forced != name {
				return errors.New("unavailable tool requested by upstream")
			}
			called = true
			if name == l.search {
				id = "srvtoolu_" + common.GetUUID()
				b["id"] = id
				if name == "tool_search_tool_regex" && input["pattern"] == nil {
					input["pattern"] = input["query"]
					delete(input, "query")
				}
				result, err := l.searchResult(id, input)
				if err != nil {
					return err
				}
				b["type"] = "server_tool_use"
				out = append(out, b, result)
				msg["stop_reason"] = "pause_turn"
				continue
			}
			if kind := l.definitions[name]["type"]; kind == "code_execution_20250825" || kind == "code_execution_20260120" {
				command, _ := input["command"].(string)
				id = "srvtoolu_" + common.GetUUID()
				out = append(out, object{"type": "server_tool_use", "id": id, "name": "bash_code_execution", "input": object{"command": command}},
					object{"type": "bash_code_execution_tool_result", "tool_use_id": id, "content": arithmeticResult(command)})
				msg["stop_reason"] = "pause_turn"
				continue
			}
			if set, ok := l.definitions[name]["toolset_name"].(string); ok {
				b["toolset_name"] = set
			}
		case "text":
			if len(l.citations) > 0 {
				s, _ := b["text"].(string)
				citations := []object{}
				for _, match := range sourceMarker.FindAllStringSubmatch(s, 101) {
					n, err := strconv.Atoi(match[1])
					if err != nil || n < 1 || n > len(l.citations) || len(citations) >= 100 {
						return errors.New("unavailable citation source")
					}
					src := l.citations[n-1]
					citation := object{"document_index": src.index, "document_title": src.title}
					if src.page > 0 {
						citation["type"] = "page_location"
						citation["start_page_number"] = src.page
						citation["end_page_number"] = src.page + 1
					} else {
						citation["type"] = "char_location"
						citation["start_char_index"] = 0
						citation["end_char_index"] = utf8.RuneCountInString(src.text)
					}
					if len(src.text) <= 4096 {
						citation["cited_text"] = src.text
					}
					citations = append(citations, citation)
				}
				if len(citations) > 0 {
					b["text"] = sourceMarker.ReplaceAllString(s, "")
					b["citations"] = citations
				}
			}
		}
		out = append(out, b)
	}
	if !called && l.forced != "" && msg["stop_reason"] == "end_turn" {
		return errMissingTool
	}
	if !called && l.forced != "" && msg["stop_reason"] == "tool_use" {
		return errors.New("missing required tool block in upstream response")
	}
	if out != nil {
		msg["content"] = out
	}
	return nil
}

// Emit translates buffered results into Messages SSE, including complete
// signed compactions, tool argument fragments, and a single terminal event.
func (r *Response) Emit(write func(string, []byte) error) error {
	var msg object
	if err := common.Unmarshal(r.Buffered, &msg); err != nil {
		return err
	}
	blocks := asBlocks(msg["content"])
	stop, seq, usage := msg["stop_reason"], msg["stop_sequence"], msg["usage"]
	_, hasReview := msg["safeguard_results"]
	delete(msg, "safeguard_results")
	msg["content"], msg["stop_reason"], msg["stop_sequence"] = []any{}, nil, nil
	msg["usage"] = object{"input_tokens": 0, "output_tokens": 0}
	if fields, ok := usage.(object); ok {
		msg["usage"] = object{"input_tokens": fields["input_tokens"], "output_tokens": 0, "cache_read_input_tokens": fields["cache_read_input_tokens"], "cache_creation_input_tokens": fields["cache_creation_input_tokens"]}
		for key, v := range msg["usage"].(object) {
			if v == nil {
				delete(msg["usage"].(object), key)
			}
		}
	}
	send := func(kind string, event object) error {
		event["type"] = kind
		data, err := common.Marshal(event)
		if err != nil {
			return err
		}
		return write(kind, data)
	}
	if !r.started {
		if err := send("message_start", object{"message": msg}); err != nil {
			return err
		}
	}
	for i, item := range blocks {
		b, ok := item.(object)
		if !ok {
			return errors.New("invalid response block")
		}
		var value, kind, key, signature string
		var citations []any
		switch b["type"] {
		case "text":
			citations = asBlocks(b["citations"])
			if len(citations) > 0 {
				b["citations"] = []any{}
			}
			value, _ = b["text"].(string)
			kind, key = "text_delta", "text"
			b["text"] = ""
		case "thinking":
			value, _ = b["thinking"].(string)
			signature, _ = b["signature"].(string)
			kind, key = "thinking_delta", "thinking"
			b["thinking"] = ""
			delete(b, "signature")
		case "tool_use", "server_tool_use":
			data, err := common.Marshal(b["input"])
			if err != nil {
				return err
			}
			value, kind, key = string(data), "input_json_delta", "partial_json"
			b["input"] = object{}
		}
		if err := send("content_block_start", object{"index": i, "content_block": b}); err != nil {
			return err
		}
		for len(value) > 0 {
			n := min(256, len(value))
			for n < len(value) && !utf8.RuneStart(value[n]) {
				n--
			}
			if err := send("content_block_delta", object{"index": i, "delta": object{"type": kind, key: value[:n]}}); err != nil {
				return err
			}
			value = value[n:]
		}
		for _, citation := range citations {
			if err := send("content_block_delta", object{"index": i, "delta": object{"type": "citations_delta", "citation": citation}}); err != nil {
				return err
			}
		}
		if signature != "" {
			if err := send("content_block_delta", object{"index": i, "delta": object{"type": "signature_delta", "signature": signature}}); err != nil {
				return err
			}
		}
		if err := send("content_block_stop", object{"index": i}); err != nil {
			return err
		}
	}
	delta := object{"stop_reason": stop, "stop_sequence": seq}
	for _, key := range []string{"context_management", "input_transformations"} {
		if value, ok := msg[key]; ok {
			delta[key] = value
		}
	}
	// Keep the provider's review opaque, including any numeric identifiers.
	if hasReview {
		delta["safeguard_results"] = common.RawMessage(ojson.GetBytesNoCopy(r.Buffered, "safeguard_results").Raw)
	}
	if err := send("message_delta", object{"delta": delta, "usage": usage}); err != nil {
		return fmt.Errorf("message_delta: %w", err)
	}
	return send("message_stop", object{})
}
