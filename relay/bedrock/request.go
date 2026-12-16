// Package bedrock validates the native Bedrock Messages protocol at the
// client boundary, independently of the selected upstream protocol.
package bedrock

import (
	"errors"
	"fmt"
	"mime"
	"strings"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/gin-gonic/gin"
)

func modelID(name string) string {
	for _, prefix := range []string{"us.", "eu.", "global.", "apac.", "jp.", "au."} {
		if rest, ok := strings.CutPrefix(name, prefix+"anthropic."); ok {
			name = rest
			break
		}
	}
	name = strings.TrimPrefix(name, "anthropic.")
	name = strings.TrimSuffix(name, ":0")
	name = strings.TrimSuffix(name, "-v1")
	name = strings.TrimSuffix(name, "-v2")
	for _, date := range []string{"-20250219", "-20250514", "-20250805", "-20250929", "-20251001", "-20251101"} {
		name = strings.TrimSuffix(name, date)
	}
	return name
}

type requestRules struct {
	model       string
	betas       map[string]bool
	tools       map[string]bool
	breakpoints int
	lastTTL     string
	signatures  map[string]bool
	citations   bool
}

func (r *requestRules) claude5() bool {
	_, version, ok := strings.Cut(strings.TrimPrefix(r.model, "claude-"), "-")
	return ok && (version == "5" || strings.HasPrefix(version, "5-"))
}

// Validate the original object as well as the DTO. Unknown or duplicate
// fields would otherwise disappear on conversion but survive passthrough.
func ValidateRequest(c *gin.Context, req *dto.ClaudeRequest) error {
	// A retry can be the first channel with validation enabled.
	if validated, ok := c.Get("bedrock.validated"); ok && validated == req {
		return nil
	}
	h := c.Request.Header
	media, _, err := mime.ParseMediaType(h.Get("Content-Type"))
	if len(h.Values("Content-Type")) != 1 || err != nil || media != "application/json" {
		return errors.New("Content-Type must be application/json")
	}
	if len(h.Values("anthropic-version")) != 1 || h.Get("anthropic-version") != "2023-06-01" {
		return errors.New("anthropic-version must be 2023-06-01")
	}
	storage, err := common.GetBodyStorage(c)
	if err != nil {
		return err
	}
	raw, err := storage.Bytes()
	if err != nil {
		return err
	}
	body := ojson.GetBytesNoCopy(raw, "@this")
	if !body.IsObject() || !ojson.ValidBytes(raw) {
		return errors.New("expected a JSON object")
	}
	if err = fields(body, "model messages system max_tokens stream temperature top_p top_k stop_sequences metadata tools tool_choice cache_control thinking output_config output_format context_management compaction safeguards"); err != nil {
		return err
	}
	if req.MaxTokens == nil || *req.MaxTokens == 0 {
		return errors.New("max_tokens must be a positive integer")
	}
	if s := body.Get("stream"); s.Exists() && s.Type != ojson.True && s.Type != ojson.False {
		return errors.New("stream must be a boolean")
	}
	rules := requestRules{
		model: modelID(req.Model), betas: make(map[string]bool),
		tools: make(map[string]bool), signatures: make(map[string]bool),
	}
	if !strings.HasPrefix(rules.model, "claude-") {
		return errors.New("expected a Claude model ID")
	}
	for _, line := range c.Request.Header.Values("anthropic-beta") {
		for part := range strings.SplitSeq(line, ",") {
			beta := strings.TrimSpace(part)
			switch beta {
			case "context-management-2025-06-27", "compact-2026-01-12", "compact-2026-09-04", "thinking-binding-controls-2026-08-01",
				"mid-conversation-tool-changes-2026-07-01", "mid-conversation-output-config-2026-07-01", "inline-tools-2026-09-15",
				"prompt-caching-2024-07-31", "extended-cache-ttl-2025-04-11", "structured-outputs-2025-11-13",
				"tool-search-tool-2025-10-19", "fine-grained-tool-streaming-2025-05-14", "computer-use-2025-11-24", "computer-use-2025-01-24",
				"token-efficient-tools-2025-02-19", "interleaved-thinking-2025-05-14", "effort-2025-11-24", "context-1m-2025-08-07", "output-128k-2025-02-19":
				rules.betas[beta] = true
			default:
				return errors.New("unsupported anthropic-beta value for Bedrock Messages")
			}
		}
	}
	if err = rules.generation(body, req); err != nil {
		return err
	}
	if err := rules.content(body); err != nil {
		return err
	}
	c.Set("bedrock.validated", req)
	return nil
}

func fields(obj ojson.Result, allowed string) error {
	if !obj.IsObject() {
		return errors.New("expected a JSON object")
	}
	seen := make(map[string]bool)
	var err error
	obj.ForEach(func(k, _ ojson.Result) bool {
		key := k.Str
		if seen[key] {
			err = errors.New("duplicate request field")
			return false
		}
		seen[key] = true
		for name := range strings.SplitSeq(allowed, " ") {
			if key == name {
				return true
			}
		}
		err = fmt.Errorf("unsupported request field %.80q", key)
		return false
	})
	return err
}

func (r *requestRules) generation(body ojson.Result, req *dto.ClaudeRequest) error {
	adaptiveOnly := r.claude5() || r.model == "claude-opus-4-7" || r.model == "claude-opus-4-8"
	adaptive := adaptiveOnly || r.model == "claude-sonnet-4-6" || r.model == "claude-opus-4-6"
	if adaptiveOnly && (req.Temperature != nil || req.TopP != nil || req.TopK != nil) {
		return errors.New("sampling parameters are not supported by this model")
	}
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 1) || req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) || req.TopK != nil && *req.TopK < 0 {
		return errors.New("invalid sampling parameter")
	}
	if req.Temperature != nil && req.TopP != nil && !strings.HasPrefix(r.model, "claude-3-") {
		return errors.New("set either temperature or top_p")
	}
	config := body.Get("output_config")
	if config.Exists() {
		if err := fields(config, "effort format"); err != nil {
			return err
		}
	}
	effort := config.Get("effort")
	if effort.Exists() {
		switch effort.Str {
		case "low", "medium", "high", "xhigh", "max":
			if string(reasoning.ClaudeEffort(r.model, reasoning.Effort(effort.Str))) != effort.Str {
				return errors.New("unsupported output_config.effort for model")
			}
		default:
			return errors.New("invalid output_config.effort")
		}
	}
	if thinking := body.Get("thinking"); thinking.Exists() {
		if err := fields(thinking, "type budget_tokens display block_binding"); err != nil {
			return err
		}
		mode := thinking.Get("type").Str
		if mode != "enabled" && thinking.Get("budget_tokens").Exists() {
			return errors.New("budget_tokens requires enabled thinking")
		}
		switch mode {
		case "adaptive":
			if !adaptive {
				return errors.New("adaptive thinking is not supported by this model")
			}
		case "enabled":
			budget := req.Thinking.BudgetTokens
			interleaved := r.betas["interleaved-thinking-2025-05-14"] && len(body.Get("tools").Array()) > 0
			if adaptiveOnly || budget == nil || *budget < 1024 || (!interleaved && uint(*budget) >= *req.MaxTokens) {
				return errors.New("invalid extended thinking budget or model")
			}
			if req.Temperature != nil && *req.Temperature != 1 || req.TopK != nil || req.TopP != nil && *req.TopP < 0.95 {
				return errors.New("invalid sampling parameters for extended thinking")
			}
		case "between_tools", "disabled":
			if (r.model == "claude-sonnet-5-5" || r.model == "claude-opus-5" || r.model == "claude-haiku-5-5") && (effort.Str == "max" || effort.Str == "xhigh") {
				return errors.New("effort must not exceed high with thinking disabled")
			}
			if (mode == "between_tools") != (r.model == "claude-sonnet-5-5") || strings.HasPrefix(r.model, "claude-fable-") || strings.HasPrefix(r.model, "claude-mythos-") || r.model == "claude-opus-5-5" {
				return errors.New("thinking cannot be disabled on this model")
			}
		default:
			return errors.New("invalid thinking.type")
		}
		if display := thinking.Get("display"); display.Exists() && display.Str != "omitted" && display.Str != "summarized" {
			return errors.New("invalid thinking.display")
		}
		if binding := thinking.Get("block_binding"); binding.Exists() {
			if !r.betas["thinking-binding-controls-2026-08-01"] || mode != "adaptive" || fields(binding, "prefix_mismatch_behavior") != nil {
				return errors.New("invalid thinking.block_binding or missing beta")
			}
			switch binding.Get("prefix_mismatch_behavior").Raw {
			case "", "null", "\"error\"", "\"drop_block\"":
			default:
				return errors.New("invalid prefix_mismatch_behavior")
			}
		}
	}
	format := config.Get("format")
	if legacy := body.Get("output_format"); legacy.Exists() {
		if format.Exists() || !r.betas["structured-outputs-2025-11-13"] {
			return errors.New("output_format requires the structured outputs beta and no output_config.format")
		}
		format = legacy
	}
	if format.Exists() && (format.Get("type").Str != "json_schema" || !format.Get("schema").IsObject()) {
		return errors.New("expected a JSON schema output format")
	}
	if management := body.Get("context_management"); management.Exists() {
		if !management.Get("edits").IsArray() {
			return errors.New("context_management.edits must be an array")
		}
		for _, edit := range management.Get("edits").Array() {
			switch edit.Get("type").Str {
			case "clear_thinking_20251015", "clear_tool_uses_20250919":
				if !r.betas["context-management-2025-06-27"] {
					return errors.New("missing context management beta")
				}
			case "compact_20260112":
				if !adaptive || !r.betas["compact-2026-01-12"] {
					return errors.New("unsupported compaction model or missing beta")
				}
			default:
				return errors.New("unsupported context management edit")
			}
		}
	}
	if compact := body.Get("compaction"); compact.Exists() {
		if !r.betas["compact-2026-09-04"] || !strings.HasSuffix(r.model, "-5-5") || compact.Get("type").Str != "summarize" || fields(compact, "type instructions") != nil {
			return errors.New("unsupported compaction request, model or beta")
		}
		if instructions := compact.Get("instructions"); instructions.Exists() && instructions.Type != ojson.String {
			return errors.New("compaction.instructions must be a string")
		}
	}
	if guards := body.Get("safeguards"); guards.Exists() {
		if !guards.IsArray() {
			return errors.New("safeguards must be an array")
		}
		for _, guard := range guards.Array() {
			if guard.Get("type").Str != "dangerous_tool_use" || !guard.Get("classifier_context").IsObject() {
				return errors.New("invalid safeguard")
			}
		}
	}
	return nil
}
