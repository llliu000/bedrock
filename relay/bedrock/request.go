// Package bedrock validates the native Bedrock Messages protocol at the
// client boundary, independently of the selected upstream protocol.
package bedrock

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"mime"
	"strings"
	"time"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/QuantumNous/new-api/setting/modelfingerprint"
	"github.com/gin-gonic/gin"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

// modelID returns the public canonical model ID for a client or upstream model
// name. Registered aliases (Kiro dotted names, dated snapshots, Bedrock model
// IDs and inference profiles, the [1m] shorthand, reasoning-suffixed names)
// collapse to the same canonical ID. Unknown names keep their spelling
// (NormalizeAlias leaves non-Claude names untouched) so legacy claude-* IDs
// still pass the prefix check.
func modelID(name string) string {
	if canonical, ok := modelfingerprint.Canonical(name); ok {
		return canonical
	}
	if base := reasoningBase(name); base != "" && base != name {
		if canonical, ok := modelfingerprint.Canonical(base); ok {
			return canonical
		}
		return modelfingerprint.NormalizeAlias(base)
	}
	return modelfingerprint.NormalizeAlias(name)
}

type requestRules struct {
	optional, unions   int
	request            *dto.ClaudeRequest
	digest             [32]byte
	format             *jsonschema.Schema
	strict             map[string]*jsonschema.Schema
	documents          []document
	readPDF            func([]byte, time.Time) (int, error)
	deadline           time.Time
	explicitCompaction bool
	automaticCache     bool
	computer           bool
	compactEdit        bool
	toolSearch         bool
	codeExecution      bool
	fineToolStreaming  bool
	guarded            bool
	guardedToolTurn    bool
	requiredTool       string
	fixedEffort        reasoning.Effort
	model              string
	betas              map[string]bool
	tools              map[string]bool
	breakpoints        int
	lastTTL            string
	signatures         map[string]bool
	citations          bool
}

const fallbackBeta = "server-side-fallback-2026-07-01"
const safeguardBeta = "dangerous-tool-use-2026-09-03"
const fineToolBeta = "fine-grained-tool-streaming-2025-05-14"

// Validate the original object as well as the DTO. Unknown or duplicate
// fields would otherwise disappear on conversion but survive passthrough.
func ValidateRequest(c *gin.Context, req *dto.ClaudeRequest, readPDF func([]byte, time.Time) (int, error)) error {
	// A retry can be the first channel with validation enabled.
	if validated, ok := c.Get("bedrock.validated"); ok && validated.(*requestRules).request == req {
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
	if err = fields(body, "model messages system max_tokens stream temperature top_p top_k stop_sequences metadata tools tool_choice cache_control thinking output_config output_format context_management compaction safeguards fallbacks"); err != nil {
		return err
	}
	if req.MaxTokens == nil || *req.MaxTokens == 0 {
		return errors.New("max_tokens must be a positive integer")
	}
	if s := body.Get("stream"); s.Exists() && s.Type != ojson.True && s.Type != ojson.False {
		return errors.New("stream must be a boolean")
	}
	rules := requestRules{
		request: req, readPDF: readPDF, strict: make(map[string]*jsonschema.Schema),
		digest: sha256.Sum256(raw), automaticCache: body.Get("cache_control").Exists(),
		model: modelID(req.Model), betas: make(map[string]bool),
		tools: make(map[string]bool), signatures: make(map[string]bool),
	}
	if base, _, ok, err := reasoning.ParseClaudeModelSuffix(req.Model, true); ok && err == nil {
		rules.model = modelID(base)
	}
	// Model identity is validated against the fingerprint registry: registered
	// Claude aliases resolve to their canonical "claude-*" ID, and unregistered
	// names must still look like a Claude model. Non-Claude models (DeepSeek,
	// GLM, GPT, ...) are rejected here and never reach a Bedrock Messages
	// channel.
	if model, ok := modelfingerprint.Default().Lookup(rules.model); ok {
		rules.model = model.CanonicalID
	}
	if id, ok := strings.CutPrefix(rules.model, "claude-"); !ok || id == "" || strings.ContainsAny(id, " \t\r\n") {
		return errors.New("unsupported Claude model ID")
	}
	if metadata := body.Get("metadata"); metadata.Exists() {
		if err := fields(metadata, "user_id"); err != nil {
			return err
		}
		if id := metadata.Get("user_id"); id.Exists() && (id.Type != ojson.String || len(id.Str) > 256) {
			return errors.New("invalid metadata.user_id")
		}
	}
	for _, line := range c.Request.Header.Values("anthropic-beta") {
		for part := range strings.SplitSeq(line, ",") {
			beta := strings.TrimSpace(part)
			switch beta {
			case fallbackBeta, safeguardBeta, "context-management-2025-06-27", "compact-2026-01-12", "compact-2026-09-04", "thinking-binding-controls-2026-08-01",
				"mid-conversation-tool-changes-2026-07-01", "mid-conversation-output-config-2026-07-01", "inline-tools-2026-09-15",
				"prompt-caching-2024-07-31", "extended-cache-ttl-2025-04-11", "structured-outputs-2025-11-13",
				"tool-search-tool-2025-10-19", fineToolBeta, "computer-use-2025-11-24", "computer-use-2025-01-24",
				"token-efficient-tools-2025-02-19", "interleaved-thinking-2025-05-14", "effort-2025-11-24", "context-1m-2025-08-07", "output-128k-2025-02-19":
				rules.betas[beta] = true
			default:
				return errors.New("unsupported anthropic-beta value for Bedrock Messages")
			}
		}
	}
	// With no configured substitute the SDK's default policy retains the
	// original response, including refusal. Don't reroute to unpriced models.
	if value := body.Get("fallbacks"); value.Exists() {
		if !rules.betas[fallbackBeta] {
			return errors.New("fallbacks requires the server-side-fallback-2026-07-01 beta")
		}
		if value.Str != "default" && !(value.IsArray() && len(value.Array()) == 0) {
			return errors.New("fallbacks must be 'default' or an empty list; no substitute models are configured")
		}
	}
	if err = rules.generation(body, req); err != nil {
		return err
	}
	if err := rules.content(body); err != nil {
		return err
	}
	// An empty turn after tool results can be intentional. For automatic
	// selection, only recover an empty initial stream with tools available.
	rules.guardedToolTurn = rules.guarded && (rules.requiredTool != "" ||
		body.Get("stream").Bool() && len(req.Messages) == 1 && len(rules.tools) > 0 && body.Get("tool_choice.type").Str != "none")
	c.Set("bedrock.validated", &rules)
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
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 1) || req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) || req.TopK != nil && *req.TopK < 0 {
		return errors.New("invalid sampling parameter")
	}
	config := body.Get("output_config")
	if config.Exists() {
		if err := fields(config, "effort format"); err != nil {
			return err
		}
	}
	if err := validateEffort(config.Get("effort")); err != nil {
		return err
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
		case "between_tools", "disabled":
			fixed, err := reasoning.ValidateClaudeThinkingOff(r.model, mode, reasoning.Effort(config.Get("effort").Str))
			if err != nil {
				return err
			}
			r.fixedEffort = fixed
			if thinking.Get("display").Exists() {
				return fmt.Errorf("thinking.display is not supported with thinking.type.%s", mode)
			}
		case "enabled":
			budget := req.Thinking.BudgetTokens
			interleaved := r.betas["interleaved-thinking-2025-05-14"] && len(body.Get("tools").Array()) > 0
			if budget == nil || *budget < 1024 || (!interleaved && uint(*budget) >= *req.MaxTokens) {
				return errors.New("invalid extended thinking budget")
			}
			if req.Temperature != nil && *req.Temperature != 1 || req.TopK != nil || req.TopP != nil && *req.TopP < 0.95 {
				return errors.New("invalid sampling parameters for extended thinking")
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
				return errors.New("thinking.block_binding.prefix_mismatch_behavior must be 'error' or 'drop_block'")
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
	if format.Exists() {
		if fields(format, "type schema") != nil || format.Get("type").Str != "json_schema" {
			return errors.New("expected a JSON schema output format")
		}
		schema, err := r.compileSchema(format.Get("schema"))
		if err != nil {
			return err
		}
		r.format = schema
	}
	if management := body.Get("context_management"); management.Exists() {
		if err := r.contextManagement(management); err != nil {
			return err
		}
	}
	if compact := body.Get("compaction"); compact.Exists() {
		r.explicitCompaction = true
		choice := body.Get("tool_choice.type").Str
		if body.Get("context_management").Exists() || body.Get("stop_sequences").Exists() || format.Exists() || choice == "tool" || choice == "any" {
			return errors.New("compaction cannot be combined with context_management, stop_sequences, structured output or forced tool choice")
		}
		if !r.betas["compact-2026-09-04"] {
			return errors.New("compaction requires the compact-2026-09-04 beta")
		}
		if compact.Get("type").Str != "summarize" || fields(compact, "type instructions") != nil {
			return errors.New("compaction.type must be 'summarize' with optional instructions")
		}
		if instructions := compact.Get("instructions"); instructions.Exists() && instructions.Type != ojson.String {
			return errors.New("compaction.instructions must be a string")
		}
	}
	if guards := body.Get("safeguards"); guards.Exists() {
		if !guards.IsArray() {
			return errors.New("safeguards must be an array")
		}
		entries := guards.Array()
		r.guarded = len(entries) > 0
		for i, guard := range entries {
			if err := fields(guard, "type classifier_context"); err != nil {
				return fmt.Errorf("safeguards[%d]: %w", i, err)
			}
			if guard.Get("type").Str != "dangerous_tool_use" {
				return fmt.Errorf("safeguards[%d].type must be 'dangerous_tool_use'", i)
			}
			if ctx := guard.Get("classifier_context"); ctx.Exists() && !ctx.IsObject() {
				return fmt.Errorf("safeguards[%d].classifier_context must be an object", i)
			}
		}
	}
	return nil
}

func validateEffort(value ojson.Result) error {
	if !value.Exists() {
		return nil
	}
	switch value.Str {
	case "low", "medium", "high", "xhigh", "max":
		return nil
	default:
		return errors.New("unsupported output_config.effort value, expected 'low', 'medium', 'high', 'xhigh' or 'max'")
	}
}
