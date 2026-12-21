package relay

import (
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/logger"
	"github.com/QuantumNous/new-api/relay/bedrock"
	"github.com/QuantumNous/new-api/relay/channel"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relay/helper"
	"github.com/QuantumNous/new-api/relay/requestplugin"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/QuantumNous/new-api/service"
	"github.com/QuantumNous/new-api/setting/model_setting"

	"github.com/gin-gonic/gin"
)

func ClaudeHelper(c *gin.Context, info *relaycommon.RelayInfo) (newAPIError *types.NewAPIError) {
	// Every error leaving this handler uses the Bedrock error dialect on the
	// Anthropic envelope (error.type + x-amzn-ErrorType). Mapping at the exit
	// keeps all validation, conversion and upstream error paths consistent.
	defer func() {
		if newAPIError != nil {
			newAPIError = bedrock.ApplyErrorProfile(c, newAPIError)
		}
	}()

	info.InitChannelMeta(c)

	claudeReq, ok := info.Request.(*dto.ClaudeRequest)

	if !ok {
		return types.NewErrorWithStatusCode(fmt.Errorf("invalid request type, expected *dto.ClaudeRequest, got %T", info.Request), types.ErrorCodeInvalidRequest, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
	}

	validate := info.ChannelSetting.BedrockClaudeValidation && c.Request.URL.Path == "/v1/messages"
	if validate {
		if err := bedrock.ValidateRequest(c, claudeReq, requestplugin.PDFPages); err != nil {
			return types.WithClaudeError(types.ClaudeError{Type: "invalid_request_error", Message: err.Error()}, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
		}
	}

	request, err := common.DeepCopy(claudeReq)
	if err != nil {
		return types.NewError(fmt.Errorf("failed to copy request to ClaudeRequest: %w", err), types.ErrorCodeInvalidRequest, types.ErrOptionWithSkipRetry())
	}
	if !validate {
		// Preserve the previous typed request on channels that have not
		// opted into compaction iteration accounting.
		request.Compaction = nil
	}

	err = helper.ModelMappedHelper(c, info, request)
	if err != nil {
		return bedrock.NewValidationError(c, err)
	}
	if err := helper.ApplyReasoningModelSuffix(c, info, request); err != nil {
		return newConvertRequestFailedError(c, info, err)
	}

	adaptor := GetAdaptor(info.ApiType)
	if adaptor == nil {
		return types.NewError(fmt.Errorf("invalid api type: %d", info.ApiType), types.ErrorCodeInvalidApiType, types.ErrOptionWithSkipRetry())
	}
	adaptor.Init(info)

	if info.ChannelSetting.SystemPrompt != "" {
		if request.System == nil {
			request.SetStringSystem(info.ChannelSetting.SystemPrompt)
		} else if info.ChannelSetting.SystemPromptOverride {
			common.SetContextKey(c, constant.ContextKeySystemPromptOverride, true)
			if request.IsStringSystem() {
				existing := strings.TrimSpace(request.GetStringSystem())
				if existing == "" {
					request.SetStringSystem(info.ChannelSetting.SystemPrompt)
				} else {
					request.SetStringSystem(info.ChannelSetting.SystemPrompt + "\n" + existing)
				}
			} else {
				systemContents := request.ParseSystem()
				newSystem := dto.ClaudeMediaMessage{Type: dto.ContentTypeText}
				newSystem.SetText(info.ChannelSetting.SystemPrompt)
				if len(systemContents) == 0 {
					request.System = []dto.ClaudeMediaMessage{newSystem}
				} else {
					request.System = append([]dto.ClaudeMediaMessage{newSystem}, systemContents...)
				}
			}
		}
	}

	if !validate {
		return sendClaudeRequest(c, info, adaptor, request, false, false)
	}
	check := bedrock.Begin(c, info.UpstreamModelName, info.IsStream)
	check.SetPublicModel(info.OriginModelName)
	check.SetPool(info.ChannelSetting.Pool)
	defer bedrock.End(c)
	if info.IsStream && check.ShouldHoldToolStart() && !info.DisablePing {
		info.DisablePing = true
		defer func() { info.DisablePing = false }()
	}
	check.Observe(info.UserId, info.ChannelId, info.StartTime)
	// Channel capabilities are explicit opt-ins. Anything the channel has not
	// declared is unsupported (native PDF, native tools, fine-grained tool
	// streaming, computer use, safeguards) and is either simulated locally or
	// rejected with a Bedrock validation error.
	// An explicit channel capability wins; otherwise the upstream pool's
	// capability matrix (plus the model fingerprint) decides. The fallback
	// capability below stays an explicit opt-in.
	nativePDF := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityNativePDF)
	nativeTools := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityNativeTools)
	fineToolStreaming := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityFineGrainedToolStreaming)
	computerUse := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityComputerUse)
	safeguards := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilitySafeguards)
	promptCache := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityPromptCache)
	thinking := bedrock.ChannelCapability(info.ChannelSetting, info.UpstreamModelName, bedrock.CapabilityThinking)
	canUseNative := true
	if check.HasPDF() && !nativePDF {
		canUseNative = false
	}
	if check.FineToolStreaming() && !fineToolStreaming {
		canUseNative = false
	}
	if check.SafeguardsRequested() && !safeguards {
		canUseNative = false
	}
	if check.ComputerTools() && !computerUse {
		canUseNative = false
	}
	if check.HasCacheControl() && !promptCache {
		// Local conversion drops cache_control checkpoints. Without the
		// prompt_cache capability the request takes that path instead of
		// pretending the upstream will honor cache breakpoints.
		canUseNative = false
	}
	if check.HasThinking() && !thinking {
		// Local conversion applies the compatibility thinking presentation;
		// a channel that has not declared thinking does not get native
		// thinking parameters.
		canUseNative = false
	}
	nativeMessages := canUseNative && (info.ChannelType == constant.ChannelTypeAnthropic ||
		(info.ChannelType == constant.ChannelTypeAws && (check.HasPDF() || check.FineToolStreaming() || check.ThinkingOff() || check.SafeguardsRequested())) ||
		(info.ChannelType == constant.ChannelTypeVertexAi && check.HasPDF() && !check.SafeguardsRequested()))
	if nativeMessages && check.CanRelayMessages(request) {
		if err := check.CachePrefixes(); err != nil {
			return newConvertRequestFailedError(c, info, err)
		}
		// Preserve the original for a possible retry. Adaptors can
		// mutate both the DTO and the upstream streaming preference.
		native, err := common.DeepCopy(request)
		if err != nil {
			return newConvertRequestFailedError(c, info, err)
		}
		if fineToolStreaming {
			if err := check.ApplyToolStreaming(native); err != nil {
				return newConvertRequestFailedError(c, info, err)
			}
		}
		if fallback, apiErr := tryClaudeMessages(c, info, adaptor, native, true); !fallback {
			return apiErr
		}
		if check.EmptyGuardedTurn() {
			// Keep the original tools, beta headers and classifier context.
			return retryClaudeToolRequest(c, info, adaptor, request, check)
		}
	}
	if err := check.Prepare(request, info.GetEstimatePromptTokens(), requestplugin.PDFTextPages); err != nil {
		return types.WithClaudeError(types.ClaudeError{Type: "invalid_request_error", Message: err.Error()}, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
	}
	// Local extensions have been consumed. Keep the original headers and
	// streaming preference intact for retries on other channels.
	headers, stream, beta := c.Request.Header, info.IsStream, info.IsClaudeBetaQuery
	c.Request.Header = headers.Clone()
	c.Request.Header.Del("Anthropic-Beta")
	info.IsClaudeBetaQuery = false
	info.IsStream = request.IsStream(c.Request)
	defer func() {
		c.Request.Header, info.IsStream, info.IsClaudeBetaQuery = headers, stream, beta
	}()
	typedChannel := info.ChannelType == constant.ChannelTypeAnthropic
	switch info.ChannelType {
	case constant.ChannelTypeAws, constant.ChannelTypeOpenAI, constant.ChannelTypeVertexAi:
		typedChannel = check.FineToolStreaming() || check.ComputerTools()
	}
	if typedChannel && nativeTools &&
		(!check.ComputerTools() || computerUse) &&
		(!check.FineToolStreaming() || fineToolStreaming) &&
		!check.MissingRequiredTool() {
		if typed := check.ClientTools(request); typed != nil {
			if fallback, apiErr := tryClaudeMessages(c, info, adaptor, typed, false); !fallback {
				return apiErr
			}
		}
	}
	if check.MissingRequiredTool() {
		return retryClaudeToolRequest(c, info, adaptor, request, check)
	}
	return sendClaudeRequest(c, info, adaptor, request, true, false)
}

// Retry once before any output. Guarded requests stay on the native
// endpoint and the complete review is emitted in the client's format.
func retryClaudeToolRequest(c *gin.Context, info *relaycommon.RelayInfo, adaptor channel.Adaptor, request *dto.ClaudeRequest, check *bedrock.Response) *types.NewAPIError {
	info.StreamStatus = nil
	info.ClaudeConvertInfo = &relaycommon.ClaudeConvertInfo{LastMessagesType: relaycommon.LastMessageTypeNone}
	if typed := check.BeginToolFallback(c, request); typed != nil {
		return sendClaudeRequest(c, info, adaptor, typed, true, false)
	}
	stream := info.IsStream
	defer func() { info.IsStream = stream }()
	info.IsStream = false
	request.Stream = new(false)
	return sendClaudeRequest(c, info, adaptor, request, true, check.SafeguardsRequested())
}

func tryClaudeMessages(c *gin.Context, info *relaycommon.RelayInfo, adaptor channel.Adaptor, request *dto.ClaudeRequest, native bool) (fallback bool, apiErr *types.NewAPIError) {
	check := bedrock.Current(c)
	stream, model := info.IsStream, info.UpstreamModelName
	apiErr = sendClaudeRequest(c, info, adaptor, request, true, native)
	if apiErr == nil || c.Writer.Written() || c.Request.Context().Err() != nil {
		return false, apiErr
	}
	if check.EmptyGuardedTurn() || check.MissingRequiredTool() ||
		apiErr.StatusCode == http.StatusBadRequest && check.ExtensionRejected(apiErr.Error()) ||
		info.ChannelSetting.Capability(bedrock.CapabilityServerFallback) && isServerFailureBeforeOutput(apiErr) {
		info.IsStream, info.UpstreamModelName = stream, model
		return true, nil
	}
	return false, apiErr
}

// isServerFailureBeforeOutput reports whether a failed attempt can be retried
// through local simulation: nothing has been written to the client and the
// failure happened while talking to the upstream over HTTP (a non-200
// response or a connection failure). Errors that arrive after a 200 response
// (body/SSE parse failures, response validation, Claude stream error
// envelopes) already consumed upstream work and must not trigger a second
// prompt. The caller additionally requires the channel's fallback_on_5xx
// capability, which defaults to false.
func isServerFailureBeforeOutput(apiErr *types.NewAPIError) bool {
	if apiErr == nil || apiErr.StatusCode < 500 || apiErr.StatusCode > 599 {
		return false
	}
	return apiErr.GetErrorType() == types.ErrorTypeOpenAIError
}

func sendClaudeRequest(c *gin.Context, info *relaycommon.RelayInfo, adaptor channel.Adaptor, request *dto.ClaudeRequest, validate, native bool) (newAPIError *types.NewAPIError) {
	if !native && !model_setting.GetGlobalSettings().PassThroughRequestEnabled &&
		!info.ChannelSetting.PassThroughBodyEnabled &&
		service.ShouldChatCompletionsUseResponsesGlobal(info.ChannelId, info.ChannelType, info.OriginModelName) {
		usage, newApiErr := textRequestViaResponses(c, info, adaptor, request)
		if newApiErr != nil {
			return newApiErr
		}

		return settleClaudeResponse(c, info, usage)
	}

	var requestBody io.Reader
	// Raw passthrough would reintroduce unsupported client fields and
	// skip conversion on non-Messages upstreams.
	if !validate && (model_setting.GetGlobalSettings().PassThroughRequestEnabled || info.ChannelSetting.PassThroughBodyEnabled) {
		storage, err := common.GetBodyStorage(c)
		if err != nil {
			return types.NewErrorWithStatusCode(err, types.ErrorCodeReadRequestBodyFailed, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
		}
		if newAPIError = requestplugin.PassThrough(c, info, storage); newAPIError != nil {
			return newAPIError
		}
		requestBody = common.NewReplayableBodyReader(storage)
	} else {
		convertedRequest, err := adaptor.ConvertClaudeRequest(c, info, request)
		if err != nil {
			return newConvertRequestFailedError(c, info, err)
		}
		relaycommon.AppendRequestConversionFromRequest(info, convertedRequest)
		jsonData, err := common.Marshal(convertedRequest)
		if err != nil {
			return types.NewError(err, types.ErrorCodeConvertRequestFailed, types.ErrOptionWithSkipRetry())
		}

		// remove disabled fields for Claude API
		jsonData, err = relaycommon.RemoveDisabledFields(jsonData, info.ChannelOtherSettings, info.ChannelSetting.PassThroughBodyEnabled)
		if err != nil {
			return types.NewError(err, types.ErrorCodeConvertRequestFailed, types.ErrOptionWithSkipRetry())
		}

		if jsonData, newAPIError = requestplugin.Outbound(c, info, jsonData); newAPIError != nil {
			return newAPIError
		}
		// apply param override
		if len(info.ParamOverride) > 0 {
			jsonData, err = relaycommon.ApplyParamOverrideWithRelayInfo(jsonData, info)
			if err != nil {
				return newAPIErrorFromParamOverride(err)
			}
		}
		if newAPIError = requestplugin.Egress(c, info, jsonData); newAPIError != nil {
			return newAPIError
		}

		// Classifier context can contain local paths, rules and user names.
		if len(request.Safeguards) == 0 {
			logger.LogDebug(c, "requestBody: %s", jsonData)
		}
		body, closer, err := relaycommon.NewOutboundJSONBody(jsonData)
		if err != nil {
			return types.NewError(err, types.ErrorCodeConvertRequestFailed, types.ErrOptionWithSkipRetry())
		}
		defer closer.Close()
		jsonData = nil
		requestBody = body
	}

	statusCodeMappingStr := c.GetString("status_code_mapping")
	var httpResp *http.Response
	resp, err := adaptor.DoRequest(c, info, requestBody)
	if err != nil {
		return types.NewOpenAIError(err, types.ErrorCodeDoRequestFailed, http.StatusInternalServerError)
	}

	if resp != nil {
		httpResp = resp.(*http.Response)
		if httpResp.StatusCode != http.StatusOK {
			newAPIError = service.RelayErrorHandler(c.Request.Context(), httpResp, false)
			service.ResetStatusCode(newAPIError, statusCodeMappingStr)
			return newAPIError
		}
		if validate && !info.IsStream && strings.HasPrefix(httpResp.Header.Get("Content-Type"), "text/event-stream") {
			httpResp.Body.Close()
			return types.WithClaudeError(types.ClaudeError{Type: "api_error", Message: "expected a complete upstream message"}, http.StatusBadGateway, types.ErrOptionWithSkipRetry())
		}
		if validate && info.IsStream && strings.HasPrefix(httpResp.Header.Get("Content-Type"), "application/json") {
			info.IsStream = false
		}
		info.IsStream = info.IsStream || strings.HasPrefix(httpResp.Header.Get("Content-Type"), "text/event-stream")
	}

	usage, newAPIError := adaptor.DoResponse(c, httpResp, info)
	if newAPIError == nil {
		newAPIError = WaiveEmptyStreamFailure(c, info)
	}
	if newAPIError != nil {
		// reset status code 重置状态码
		service.ResetStatusCode(newAPIError, statusCodeMappingStr)
		return newAPIError
	}

	return settleClaudeResponse(c, info, usage.(*dto.Usage))
}

func settleClaudeResponse(c *gin.Context, info *relaycommon.RelayInfo, usage *dto.Usage) *types.NewAPIError {
	if check := bedrock.Current(c); check != nil {
		if check.Buffered != nil {
			info.IsStream = true
			helper.SetEventStreamHeaders(c)
			if err := check.Emit(func(event string, data []byte) error {
				return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: event}, string(data))
			}); err != nil && !c.Writer.Written() {
				return types.WithClaudeError(types.ClaudeError{Type: "api_error", Message: err.Error()}, http.StatusBadGateway, types.ErrOptionWithSkipRetry())
			}
		}
		if err := check.Finish(usage); err != nil {
			apiErr := types.WithClaudeError(types.ClaudeError{Type: "api_error", Message: err.Error()}, http.StatusBadGateway, types.ErrOptionWithSkipRetry())
			if !info.IsStream || !c.Writer.Written() {
				return apiErr
			}
			// Preserve settlement for partial output. Native streams may
			// have sent their own terminal error before returning usage.
			if !info.StreamStatus.ResponseFailed() {
				helper.StreamErrorData(c, info.RelayFormat, apiErr)
			}
		}
	}
	service.PostTextConsumeQuota(c, info, usage, nil)
	return nil
}
