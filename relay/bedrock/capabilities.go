package bedrock

import (
	"net/http"
	"strings"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/setting/modelfingerprint"
	"github.com/QuantumNous/new-api/tokenkit"
	"github.com/gin-gonic/gin"
)

// ContextKeyRequiredCapabilities stores the capabilities a Claude Messages
// request depends on. The distributor derives them before channel selection
// and the retry path reuses the same requirement.
const ContextKeyRequiredCapabilities = "bedrock.required_capabilities"

// contextWindow200k is the point above which a request needs a 1M-context
// model/channel.
const contextWindow200k = 200000

// contextEstimateMinBytes is the smallest body that can possibly exceed
// 200k tokens (the densest tokenizer weight is 2.68 tokens per byte). Smaller
// bodies skip the token estimate entirely.
const contextEstimateMinBytes = 70000

// RoutingCapabilities keeps only the requirements that must be satisfied by
// channel selection: prompt cache, 1M context, computer use and safeguards.
// Thinking, native PDF and fine-grained tool streaming are handled by the
// Claude handler's local simulation/extraction path and never filter channels.
func RoutingCapabilities(required []string) []string {
	var routing []string
	for _, capability := range required {
		switch capability {
		case CapabilityPromptCache, CapabilityContext1M, CapabilityComputerUse, CapabilitySafeguards:
			routing = append(routing, capability)
		}
	}
	return routing
}

// ChannelCapability resolves a channel capability: an explicit channel entry
// wins, otherwise the pool capability matrix decides. This keeps handler-side
// native/local selection consistent with the capability filter used during
// channel selection.
func ChannelCapability(setting dto.ChannelSettings, modelName, capability string) bool {
	return modelfingerprint.SupportsCapability(setting.Pool, modelName, capability, setting.Capabilities)
}

// SetRequiredCapabilities records the capabilities for the request.
func SetRequiredCapabilities(c *gin.Context, capabilities []string) {
	if c == nil || len(capabilities) == 0 {
		return
	}
	common.SetContextKey(c, ContextKeyRequiredCapabilities, capabilities)
}

// RequiredCapabilitiesFromContext returns the recorded capabilities, if any.
func RequiredCapabilitiesFromContext(c *gin.Context) []string {
	if c == nil {
		return nil
	}
	capabilities, ok := common.GetContextKeyType[[]string](c, ContextKeyRequiredCapabilities)
	if !ok {
		return nil
	}
	return capabilities
}

// RequiredCapabilities derives the channel capabilities a Claude Messages
// request depends on. The body is decoded once into the request DTO so the
// distributor can apply the requirement before selecting a channel and
// before validation. cache_control is only recognized at protocol positions
// (top level, system blocks, tool definitions and message content blocks),
// never inside tool schemas or tool inputs.
func RequiredCapabilities(raw []byte, header http.Header, model string) []string {
	if len(raw) == 0 {
		return nil
	}
	var request dto.ClaudeRequest
	if common.Unmarshal(raw, &request) != nil {
		return nil
	}
	betas := ""
	if header != nil {
		betas = strings.ToLower(strings.Join(header.Values("anthropic-beta"), ","))
	}
	var required []string
	if requestHasCacheControl(&request) {
		required = append(required, CapabilityPromptCache)
	}
	if request.Thinking != nil && request.Thinking.Type != "" && request.Thinking.Type != "disabled" {
		required = append(required, CapabilityThinking)
	}
	needs1M := strings.Contains(strings.ToLower(model), "[1m]") ||
		strings.Contains(betas, "context-1m-2025-08-07")
	if !needs1M && len(raw) >= contextEstimateMinBytes && estimateContextTokens(&request, model) > contextWindow200k {
		needs1M = true
	}
	if needs1M {
		required = append(required, CapabilityContext1M)
	}
	if strings.Contains(betas, "computer-use-2025-11-24") || strings.Contains(betas, "computer-use-2025-01-24") ||
		toolsHaveComputerUse(request.GetTools()) {
		required = append(required, CapabilityComputerUse)
	}
	if requestHasSafeguards(request.Safeguards) {
		required = append(required, CapabilitySafeguards)
	}
	if requestContainsPDF(&request) {
		required = append(required, CapabilityNativePDF)
	}
	if strings.Contains(betas, "fine-grained-tool-streaming-2025-05-14") {
		required = append(required, CapabilityFineGrainedToolStreaming)
	}
	return required
}

func hasRawValue(raw []byte) bool {
	trimmed := strings.TrimSpace(string(raw))
	return trimmed != "" && trimmed != "null"
}

// requestHasCacheControl checks the positions the Bedrock validation layer
// treats as cache checkpoints: top level, system text blocks, tool definitions
// and message content blocks.
func requestHasCacheControl(request *dto.ClaudeRequest) bool {
	if hasRawValue(request.CacheControl) {
		return true
	}
	for _, block := range request.ParseSystem() {
		if hasRawValue(block.CacheControl) {
			return true
		}
	}
	for _, entry := range request.GetTools() {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		if value, exists := tool["cache_control"]; exists && value != nil {
			return true
		}
	}
	for i := range request.Messages {
		blocks, err := request.Messages[i].ParseContent()
		if err != nil {
			continue
		}
		for _, block := range blocks {
			if hasRawValue(block.CacheControl) {
				return true
			}
		}
	}
	return false
}

func requestHasSafeguards(raw []byte) bool {
	if !hasRawValue(raw) {
		return false
	}
	var entries []any
	if common.Unmarshal(raw, &entries) != nil {
		return false
	}
	return len(entries) > 0
}

func toolsHaveComputerUse(tools []any) bool {
	for _, entry := range tools {
		tool, ok := entry.(map[string]any)
		if !ok {
			continue
		}
		kind, _ := tool["type"].(string)
		if strings.HasPrefix(kind, "computer_") {
			return true
		}
	}
	return false
}

func requestContainsPDF(request *dto.ClaudeRequest) bool {
	for i := range request.Messages {
		blocks, err := request.Messages[i].ParseContent()
		if err != nil {
			continue
		}
		for _, block := range blocks {
			if blockContainsPDF(block) {
				return true
			}
		}
	}
	return false
}

func blockContainsPDF(block dto.ClaudeMediaMessage) bool {
	if block.Type == "document" && block.Source != nil && block.Source.MediaType == "application/pdf" {
		return true
	}
	if block.Type != "tool_result" || block.Content == nil {
		return false
	}
	encoded, err := common.Marshal(block.Content)
	if err != nil {
		return false
	}
	var nested []dto.ClaudeMediaMessage
	if common.Unmarshal(encoded, &nested) != nil {
		return false
	}
	for _, child := range nested {
		if blockContainsPDF(child) {
			return true
		}
	}
	return false
}

// estimateContextTokens estimates the prompt size from the trusted text parts
// of the request (tools, system and messages without encoded media bytes).
func estimateContextTokens(request *dto.ClaudeRequest, model string) int {
	canonical := model
	if resolved, ok := modelfingerprint.Canonical(model); ok {
		canonical = resolved
	}
	meta := request.GetTokenCountMeta()
	if meta == nil {
		return 0
	}
	return tokenkit.Estimate(canonical, meta.CombineText)
}
