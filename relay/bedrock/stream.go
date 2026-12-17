package bedrock

import (
	"errors"
	"maps"
	"strings"

	"github.com/QuantumNous/new-api/common"
)

// Validate and assemble blocks that need local conversion before emitting them.
type localStream struct {
	source  Response
	message object
	blocks  []any
	parts   map[int]*strings.Builder
	bytes   int
}

func (r *Response) StreamEvent(event string, data []byte) ([]byte, error) {
	if r.err != nil {
		return nil, r.err
	}
	s := r.collect
	if s != nil && r.Buffered == nil {
		if r.err = s.source.Check(event, data); r.err != nil {
			return nil, r.err
		}
		if event != "ping" && event != "error" {
			if r.err = s.accumulate(event, data); r.err != nil {
				return nil, r.err
			}
			switch event {
			case "content_block_start":
				// A plain client tool needs no local text conversion. Once
				// it starts, forward its original ID and deltas as they arrive.
				if len(s.blocks) != 1 || s.blocks[0].(object)["type"] != "tool_use" ||
					!r.FineToolStreaming() || r.local.thinking || !r.CanRelayMessages(r.rules.request) {
					return nil, nil
				}
				r.collect = nil
			case "message_start":
				if r.local.summary {
					start := object{"type": "message_start", "message": object{"id": s.message["id"], "model": s.message["model"], "type": "message", "role": "assistant", "stop_reason": nil, "stop_sequence": nil, "content": []any{}, "usage": object{"input_tokens": 0, "output_tokens": 0}}}
					data, r.err = common.Marshal(start)
					if r.err != nil {
						return nil, r.err
					}
				}
			case "message_stop":
				full, err := common.Marshal(s.message)
				if err != nil {
					r.err = err
					return nil, err
				}
				r.collect = nil
				r.Normalize(full)
				return nil, r.err
			default:
				return nil, nil
			}
		}
	}
	if err := r.Check(event, data); err != nil {
		return nil, err
	}
	wire := r.ClientUsage(event, data)
	// A tool request can end with just a start and heartbeats. Wait for
	// content before committing its ID and usage to the client.
	if r.ShouldHoldToolStart() {
		switch event {
		case "message_start":
			r.pendingStart = string(wire)
			return nil, nil
		case "ping":
			if r.next == 0 && !r.stopping {
				return nil, nil
			}
		}
	}
	return wire, nil
}

func (r *Response) TakePendingStart() string {
	start := r.pendingStart
	r.pendingStart = ""
	return start
}

func (s *localStream) accumulate(event string, data []byte) error {
	s.bytes += len(data)
	if s.bytes > 32<<20 {
		return errors.New("local response exceeds stream conversion limit")
	}
	var e struct {
		Message object `json:"message"`
		Block   object `json:"content_block"`
		Index   int    `json:"index"`
		Delta   object `json:"delta"`
		Usage   object `json:"usage"`
	}
	if err := common.Unmarshal(data, &e); err != nil {
		return err
	}
	if (event == "content_block_delta" || event == "content_block_stop") && (e.Index < 0 || e.Index >= len(s.blocks) || s.parts[e.Index] == nil) {
		return errors.New("missing stream block")
	}
	switch event {
	case "message_start":
		if e.Message == nil || len(asBlocks(e.Message["content"])) != 0 {
			return errors.New("expected empty initial message")
		}
		s.message = e.Message
		s.blocks = asBlocks(s.message["content"])
		s.parts = make(map[int]*strings.Builder)
	case "content_block_start":
		if e.Index != len(s.blocks) {
			return errors.New("unexpected local stream block index")
		}
		b := e.Block
		p := &strings.Builder{}
		switch b["type"] {
		case "tool_use":
			// Typed client tools can return partial JSON inputs.
		case "text", "thinking":
			text, _ := b[b["type"].(string)].(string)
			p.WriteString(text)
		default:
			return errors.New("expected plain text or thinking for local conversion")
		}
		s.blocks = append(s.blocks, b)
		s.parts[e.Index] = p
	case "content_block_delta":
		p := s.parts[e.Index]
		switch e.Delta["type"] {
		case "input_json_delta":
			part, ok := e.Delta["partial_json"].(string)
			if !ok {
				return errors.New("invalid tool input fragment")
			}
			p.WriteString(part)
		case "signature_delta":
			s.blocks[e.Index].(object)["signature"] = e.Delta["signature"]
		case "text_delta", "thinking_delta":
			key := strings.TrimSuffix(e.Delta["type"].(string), "_delta")
			text, ok := e.Delta[key].(string)
			if !ok {
				return errors.New("invalid stream text")
			}
			p.WriteString(text)
		default:
			return errors.New("unexpected local conversion delta")
		}
	case "content_block_stop":
		b := s.blocks[e.Index].(object)
		if b["type"] == "tool_use" {
			if raw := s.parts[e.Index].String(); raw != "" {
				var input object
				if common.UnmarshalJsonStr(raw, &input) != nil || input == nil {
					return errors.New("invalid streamed tool input")
				}
				b["input"] = input
			}
		} else {
			b[b["type"].(string)] = s.parts[e.Index].String()
		}
		delete(s.parts, e.Index)
	case "message_delta":
		if e.Delta["stop_reason"] == nil {
			return errors.New("missing local stop reason")
		}
		s.message["stop_reason"] = e.Delta["stop_reason"]
		s.message["stop_sequence"] = e.Delta["stop_sequence"]
		usage, ok := s.message["usage"].(object)
		if !ok {
			return errors.New("missing initial usage")
		}
		maps.Copy(usage, e.Usage)
	case "message_stop":
		s.message["content"] = s.blocks
	}
	return nil
}
