package bedrock

import (
	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/tokenkit"
)

// Apply edits to the attempt copy. Local token thresholds use the gateway's
// existing estimate; provider accounting remains independent.
func (l *localRequest) editContext(req *dto.ClaudeRequest, estimate int) error {
	for _, edit := range ojson.ParseBytes(req.ContextManagement).Get("edits").Array() {
		kind := edit.Get("type").Str
		trigger := edit.Get("trigger")
		switch kind {
		case "clear_thinking_20251015":
			if edit.Get("keep").Str == "all" {
				continue
			}
			keep := int64(1)
			if n := edit.Get("keep.value"); n.Exists() {
				keep = n.Int()
			}
			cleared := 0
			for i := len(req.Messages) - 1; i >= 0; i-- {
				m := &req.Messages[i]
				if m.Role != "assistant" {
					continue
				}
				if keep > 0 {
					keep--
					continue
				}
				blocks := asBlocks(m.Content)
				if len(blocks) == 0 {
					continue
				}
				out := blocks[:0]
				hadThinking := false
				for _, item := range blocks {
					block, _ := item.(object)
					if block["type"] == "thinking" || block["type"] == "redacted_thinking" {
						hadThinking = true
						continue
					}
					out = append(out, item)
				}
				m.Content = out
				if hadThinking {
					cleared++
				}
			}
			if cleared > 0 {
				l.applied = append(l.applied, object{"type": kind, "cleared_thinking_turns": cleared})
			}
		case "clear_tool_uses_20250919":
			exclude := map[string]bool{}
			for _, name := range edit.Get("exclude_tools").Array() {
				exclude[name.Str] = true
			}
			calls := map[string]object{}
			var results []object
			for _, msg := range req.Messages {
				for _, raw := range asBlocks(msg.Content) {
					b, _ := raw.(object)
					name, _ := b["name"].(string)
					id, _ := b["id"].(string)
					if b["type"] == "tool_use" && !exclude[name] {
						calls[id] = b
					}
					ref, _ := b["tool_use_id"].(string)
					if b["type"] == "tool_result" && calls[ref] != nil {
						results = append(results, b)
					}
				}
			}
			threshold := int64(100000)
			if trigger.Exists() {
				threshold = trigger.Get("value").Int()
			}
			amount := int64(estimate)
			if trigger.Get("type").Str == "tool_uses" {
				amount = int64(len(results))
			}
			keep := 3
			if v := edit.Get("keep.value"); v.Exists() {
				keep = int(v.Int())
			}
			if amount < threshold || len(results) <= keep {
				continue
			}
			clear := results[:len(results)-keep]
			if minimum := edit.Get("clear_at_least.value"); minimum.Exists() {
				data, err := common.Marshal(clear)
				if err != nil {
					return err
				}
				if int64(tokenkit.Estimate(req.Model, string(data))) < minimum.Int() {
					continue
				}
			}
			for _, b := range clear {
				b["content"] = "[Tool result cleared]"
				if edit.Get("clear_tool_inputs").Bool() {
					calls[b["tool_use_id"].(string)]["input"] = object{}
				}
			}
			l.applied = append(l.applied, object{"type": kind, "cleared_tool_uses": len(clear)})
		case "compact_20260112":
			threshold := int64(150000)
			if trigger.Exists() {
				threshold = trigger.Get("value").Int()
			}
			if int64(estimate) < threshold {
				continue
			}
			if edit.Get("pause_after_compaction").Bool() {
				l.summary = true
				l.instructions = edit.Get("instructions").Str
				continue
			}
			l.autoCompact = true
		}
	}
	return nil
}
