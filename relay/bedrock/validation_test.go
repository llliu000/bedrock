package bedrock_test

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/relay"
	"github.com/QuantumNous/new-api/relay/bedrock"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relay/helper"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func messages(t *testing.T, body string, enabled bool) (*gin.Context, *httptest.ResponseRecorder) {
	t.Helper()
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body))
	c.Request.Header.Set("Content-Type", "application/json; charset=utf-8")
	c.Request.Header.Set("anthropic-version", "2023-06-01")
	common.SetContextKey(c, constant.ContextKeyChannelSetting, dto.ChannelSettings{BedrockClaudeValidation: enabled, PassThroughBodyEnabled: true})
	t.Cleanup(func() { common.CleanupBodyStorage(c) })
	return c, w
}

func TestBedrockClaudeRequests(t *testing.T) {
	const base = `{"model":"claude-sonnet-4-6","max_tokens":2048,"messages":[{"role":"user","content":"hi"}]`
	for _, tc := range []struct{ name, extra, beta, wantError string }{
		{"basic", "", "", ""},
		{"automatic cache", `,"cache_control":{"type":"ephemeral","ttl":"1h"}`, "", ""},
		{"ttl order", `,"system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}],"cache_control":{"type":"ephemeral","ttl":"1h"}`, "", "precede"},
		{"invalid ttl", `,"cache_control":{"type":"ephemeral","ttl":"30m"}`, "", "ttl"},
		{"duplicate limit", `,"max_tokens":1`, "", "duplicate"},
		{"unknown passthrough", `,"hidden_flag":true`, "", "unsupported"},
		{"invoke model body", `,"anthropic_version":"bedrock-2023-05-31"`, "", "unsupported"},
		{"server fallback", "", "server-side-fallback-2026-07-01", "unsupported"},
		{"adaptive", `,"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"drop_block"}}`, "thinking-binding-controls-2026-08-01", ""},
		{"manual", `,"thinking":{"type":"enabled","budget_tokens":1024}`, "", ""},
		{"invalid budget", `,"thinking":{"type":"enabled","budget_tokens":2048}`, "", "budget"},
		{"invalid effort", `,"output_config":{"effort":"maximal"}`, "", "effort"},
		{"structured", `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}`, "", ""},
		{"context management", `,"context_management":{"edits":[{"type":"clear_thinking_20251015"}]}`, "context-management-2025-06-27", ""},
		{"context missing beta", `,"context_management":{"edits":[{"type":"clear_thinking_20251015"}]}`, "", "beta"},
		{"tool search", `,"tools":[{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"},{"name":"find","input_schema":{"type":"object"},"defer_loading":true}]`, "tool-search-tool-2025-10-19,fine-grained-tool-streaming-2025-05-14", ""},
		{"deferred search", `,"tools":[{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex","defer_loading":true}]`, "", "deferred"},
		{"client tools", `,"tools":[{"type":"memory_20250818","name":"memory"},{"type":"bash_20250124","name":"bash"},{"type":"text_editor_20250728","name":"str_replace_based_edit_tool"}]`, "", ""},
		{"computer", `,"tools":[{"type":"computer_20251124","name":"computer","display_width_px":800,"display_height_px":600}]`, "computer-use-2025-11-24", ""},
		{"missing computer beta", `,"tools":[{"type":"computer_20250124","name":"computer","display_width_px":800,"display_height_px":600}]`, "", "computer"},
		{"server tool", `,"tools":[{"type":"code_execution_20260120","name":"code_execution"}]`, "", "unsupported"},
		{"invalid safeguards", `,"safeguards":{"enabled":true}`, "", "array"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := messages(t, base+tc.extra+"}", true)
			if tc.beta != "" {
				c.Request.Header.Add("anthropic-beta", tc.beta)
			}
			_, err := helper.GetAndValidateClaudeRequest(c)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestBedrockOptIn(t *testing.T) {
	const body = `{"model":"claude-opus-4-8","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`
	c, _ := messages(t, body, false)
	c.Request.Header.Del("anthropic-version")
	request, err := helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	require.ErrorContains(t, bedrock.ValidateRequest(c, request), "anthropic-version")
	c, _ = messages(t, body, true)
	c.Request.Header.Add("anthropic-version", "2023-06-01")
	_, err = helper.GetAndValidateClaudeRequest(c)
	require.ErrorContains(t, err, "anthropic-version")
	c, _ = messages(t, body, true)
	c.Request.Header.Add("anthropic-beta", "fine-grained-tool-streaming-2025-05-14")
	c.Request.Header.Add("anthropic-beta", "unknown")
	_, err = helper.GetAndValidateClaudeRequest(c)
	require.ErrorContains(t, err, "anthropic-beta")
}

func TestBedrockContentAndCapabilities(t *testing.T) {
	const document = `{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0xLjcK"},"citations":{"enabled":true}}`
	for _, tc := range []struct{ name, model, block, extra, beta, invalid string }{
		{"PDF with citations", "claude-sonnet-4-6", document, "", "", ""},
		{"invalid PDF", "claude-sonnet-4-6", strings.Replace(document, "JVBERi0xLjcK", "YWJj", 1), "", "", "PDF"},
		{"structured citations", "claude-opus-4-8", document, `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}`, "", "citations"},
		{"automatic compaction", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"context_management":{"edits":[{"type":"compact_20260112"}]}`, "compact-2026-01-12", ""},
		{"explicit compaction", "claude-opus-5-5", `{"type":"text","text":"hi"}`, `,"compaction":{"type":"summarize"}`, "compact-2026-09-04", ""},
		{"adaptive only", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"thinking":{"type":"enabled","budget_tokens":1024}`, "", "budget"},
		{"manual only", "claude-haiku-4-5", `{"type":"text","text":"hi"}`, `,"thinking":{"type":"adaptive"}`, "", "adaptive"},
		{"computer toolset", "claude-opus-5-5", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_toolset_20260801"}]`, "", ""},
		{"wrong computer version", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_20250124","name":"computer","display_width_px":100,"display_height_px":100}]`, "computer-use-2025-01-24", "computer"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := messages(t, `{"model":"`+tc.model+`","max_tokens":4096,"messages":[{"role":"user","content":[`+tc.block+`] }]`+tc.extra+"}", true)
			if tc.beta != "" {
				c.Request.Header.Set("anthropic-beta", tc.beta)
			}
			request, err := helper.GetAndValidateClaudeRequest(c)
			if tc.invalid != "" {
				require.ErrorContains(t, err, tc.invalid)
				return
			}
			require.NoError(t, err)
			if tc.beta == "compact-2026-09-04" {
				assert.JSONEq(t, `{"type":"summarize"}`, string(request.Compaction))
			}
		})
	}
}

func TestBedrockRejectsWrongModelAfterChannelConversion(t *testing.T) {
	for _, tc := range []struct {
		name           string
		channel        int
		path, response string
	}{
		{"native", constant.ChannelTypeAnthropic, "/v1/messages", `{"id":"msg_1","type":"message","model":"claude-sonnet-4-6","role":"assistant","content":[{"type":"text","text":"wrong"}],"stop_reason":"end_turn","usage":{"input_tokens":2,"output_tokens":1}}`},
		{"converted", constant.ChannelTypeOpenAI, "/v1/chat/completions", `{"id":"resp_1","object":"chat.completion","model":"claude-sonnet-4-6","choices":[{"index":0,"message":{"role":"assistant","content":"wrong"},"finish_reason":"stop"}],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				assert.Equal(t, tc.path, req.URL.Path)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tc.response))
			}))
			defer upstream.Close()
			c, w := messages(t, `{"model":"claude-opus-4-8","max_tokens":100,"messages":[{"role":"user","content":"hello"}]}`, true)
			common.SetContextKey(c, constant.ContextKeyChannelSetting, dto.ChannelSettings{BedrockClaudeValidation: true})
			common.SetContextKey(c, constant.ContextKeyChannelType, tc.channel)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
			request, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			info := relaycommon.GenRelayInfoClaude(c, request)
			apiErr := relay.ClaudeHelper(c, info)
			require.NotNil(t, apiErr)
			require.ErrorContains(t, apiErr, "response model")
			assert.Equal(t, http.StatusBadGateway, apiErr.StatusCode)
			assert.Empty(t, w.Body.String())
			assert.Nil(t, bedrock.Current(c))
		})
	}
}

func TestBedrockResponseValidation(t *testing.T) {
	const msg = `{"type":"message","id":"msg_1","role":"assistant","model":"claude-opus-4-6","content":[{"type":"text","text":"hello"}],"stop_reason":"end_turn","usage":{"input_tokens":0,"cache_read_input_tokens":42,"output_tokens":3}}`
	for _, tc := range []struct{ name, body, wantError string }{
		{"cached", msg, ""},
		{"identity mismatch", strings.Replace(msg, "opus", "sonnet", 1), "model"},
		{"negative cache", strings.Replace(msg, "42", "-1", 1), "token"},
		{"duplicate signatures", strings.Replace(msg, `{"type":"text","text":"hello"}`, `{"type":"thinking","signature":"abc"},{"type":"thinking","signature":"abc"}`, 1), "signature"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, w := messages(t, "", true)
			check := bedrock.Begin(c, "global.anthropic.claude-opus-4-6-v1", false)
			src := &http.Response{StatusCode: 200, Header: http.Header{"Set-Cookie": {"secret"}, "Request-Id": {"abc"}}}
			service.IOCopyBytesGracefully(c, src, []byte(tc.body))
			err := check.Finish(&dto.Usage{})
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				assert.False(t, c.Writer.Written())
				return
			}
			require.NoError(t, err)
			assert.Equal(t, msg, w.Body.String())
			assert.Empty(t, w.Header().Get("Set-Cookie"))
			assert.Equal(t, "abc", w.Header().Get("Request-Id"))
		})
	}
}

func TestBedrockCompactionUsage(t *testing.T) {
	c, w := messages(t, "", true)
	check := bedrock.Begin(c, "claude-opus-5-5", false)
	const msg = `{"type":"message","id":"msg_1","role":"assistant","model":"claude-opus-5-5","content":[{"type":"compaction","content":"summary","signature":"abc"}],"stop_reason":"compaction","usage":{"input_tokens":0,"output_tokens":0,"iterations":[{"type":"compaction","input_tokens":123,"cache_read_input_tokens":20,"output_tokens":9}]}}`
	service.IOCopyBytesGracefully(c, nil, []byte(msg))
	usage := &dto.Usage{PromptTokens: 123}
	require.NoError(t, check.Finish(usage))
	assert.Equal(t, 123, usage.PromptTokens)
	assert.Equal(t, 9, usage.CompletionTokens)
	assert.Equal(t, 20, usage.PromptTokensDetails.CachedTokens)
	assert.Equal(t, msg, w.Body.String())
	for _, bad := range []string{"-1", "0.5", "2147483648"} {
		check := bedrock.Begin(c, "claude-opus-5-5", false)
		require.ErrorContains(t, check.Check("", []byte(strings.Replace(msg, "123", bad, 1))), "iteration")
	}
}

func TestBedrockStream(t *testing.T) {
	const start = `{"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-opus-4-8","content":[],"usage":{"input_tokens":3,"output_tokens":0}}}`
	c, w := messages(t, "", true)
	check := bedrock.Begin(c, "claude-opus-4-8", true)
	for _, item := range []string{
		start,
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}`,
		`{"type":"message_stop"}`,
	} {
		var chunk dto.ClaudeResponse
		require.NoError(t, common.UnmarshalJsonStr(item, &chunk))
		require.NoError(t, helper.ClaudeChunkData(c, chunk, item))
		assert.Contains(t, w.Body.String(), item)
	}
	require.NoError(t, check.Finish(&dto.Usage{}))
	c, w = messages(t, "", true)
	check = bedrock.Begin(c, "claude-opus-4-8", true)
	require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_start"}, start))
	require.ErrorContains(t, check.Finish(&dto.Usage{}), "incomplete")
	require.Error(t, helper.ClaudeData(c, dto.ClaudeResponse{Type: "message_stop"}))
	assert.NotContains(t, w.Body.String(), "message_stop")
}
