package bedrock

import (
	"strings"

	"github.com/MoeForge/moego/ojson"
	kitreasoning "github.com/QuantumNous/new-api/relaykit/relayconvert/reasoning"
	"github.com/QuantumNous/new-api/setting/modelfingerprint"
	hostreasoning "github.com/QuantumNous/new-api/setting/reasoning"
)

// Channel capability names. Every capability defaults to unsupported on a
// channel; channels opt in through ChannelSettings.Capabilities.
const (
	CapabilityNativePDF                = "native_pdf"
	CapabilityNativeTools              = "native_tools"
	CapabilityFineGrainedToolStreaming = "fine_grained_tool_streaming"
	CapabilityComputerUse              = "computer_use"
	CapabilitySafeguards               = "safeguards"
	CapabilityPromptCache              = "prompt_cache"
	CapabilityThinking                 = "thinking"
	CapabilityServerFallback           = "fallback_on_5xx"
	CapabilityContext1M                = "context_1m"
)

var reasoningEffortSuffixes = []string{"-max", "-xhigh", "-high", "-medium", "-low", "-minimal", "-none"}

// reasoningBase strips reasoning modifiers (effort suffixes and @modifiers)
// from a model name.
func reasoningBase(raw string) string {
	base := hostreasoning.BaseModelName(raw)
	trimmed, _, _ := kitreasoning.TrimEffortSuffixWithSuffixes(base, reasoningEffortSuffixes)
	if trimmed == "" {
		return base
	}
	return trimmed
}

// PublicModelName returns the canonical model ID clients should see for raw.
// Registered names, including reasoning-suffixed forms such as
// claude-opus-4-8-high, resolve to their canonical fingerprint. Unregistered
// names are returned with only surrounding whitespace removed: their original
// spelling is kept (deepseek-3.2 stays deepseek-3.2).
func PublicModelName(raw string) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	if canonical, ok := modelfingerprint.Canonical(trimmed); ok {
		return canonical
	}
	if base := reasoningBase(trimmed); base != "" && base != trimmed {
		if canonical, ok := modelfingerprint.Canonical(base); ok {
			return canonical
		}
	}
	return trimmed
}

// RewriteResponseModel rewrites the top-level "model" of a complete Messages
// response body to the public model ID. Unparseable data is returned unchanged.
func RewriteResponseModel(data []byte, model string) []byte {
	if model == "" || len(data) == 0 {
		return data
	}
	out, err := ojson.SetBytes(data, "model", model)
	if err != nil {
		return data
	}
	return out
}

// RewriteMessageStartModel rewrites message_start.message.model in a streamed
// Messages event. Other events and unparseable data are returned unchanged.
func RewriteMessageStartModel(event string, data []byte, model string) []byte {
	if model == "" || event != "message_start" || len(data) == 0 {
		return data
	}
	out, err := ojson.SetBytes(data, "message.model", model)
	if err != nil {
		return data
	}
	return out
}

// HasCacheControl reports whether the validated request declares prompt cache
// checkpoints: explicit breakpoints on tools/system/messages or the automatic
// top-level control.
func (r *Response) HasCacheControl() bool {
	return r != nil && r.rules != nil && (r.rules.breakpoints > 0 || r.rules.automaticCache)
}

// HasThinking reports whether the request enables extended or adaptive
// thinking.
func (r *Response) HasThinking() bool {
	if r == nil || r.rules == nil || r.rules.request == nil || r.rules.request.Thinking == nil {
		return false
	}
	switch r.rules.request.Thinking.Type {
	case "", "disabled":
		return false
	default:
		return true
	}
}
