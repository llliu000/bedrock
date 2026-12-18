package bedrock_test

import (
	"encoding/base64"
	"fmt"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/constant"
	"github.com/QuantumNous/new-api/model"
	"github.com/QuantumNous/new-api/relay"
	"github.com/QuantumNous/new-api/relay/bedrock"
	"github.com/QuantumNous/new-api/relay/channel/claude"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relay/helper"
	"github.com/QuantumNous/new-api/relay/requestplugin"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/QuantumNous/new-api/service"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func messages(t *testing.T, body string, enabled bool) (*gin.Context, *httptest.ResponseRecorder) {
	t.Helper()
	c, w := messagesWithCapabilities(t, body, enabled, allChannelCapabilities())
	return c, w
}

// allChannelCapabilities is the legacy fixture set: tests that exercise the
// native Bedrock paths opt into every capability explicitly. Production
// channels default to none; the gating tests below use empty capabilities.
func allChannelCapabilities() map[string]bool {
	return map[string]bool{
		bedrock.CapabilityNativePDF:                true,
		bedrock.CapabilityNativeTools:              true,
		bedrock.CapabilityFineGrainedToolStreaming: true,
		bedrock.CapabilityComputerUse:              true,
		bedrock.CapabilitySafeguards:               true,
		bedrock.CapabilityPromptCache:              true,
		bedrock.CapabilityThinking:                 true,
		bedrock.CapabilityServerFallback:           true,
	}
}

func messagesWithCapabilities(t *testing.T, body string, enabled bool, capabilities map[string]bool) (*gin.Context, *httptest.ResponseRecorder) {
	t.Helper()
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body))
	c.Request.Header.Set("Content-Type", "application/json; charset=utf-8")
	c.Request.Header.Set("anthropic-version", "2023-06-01")
	common.SetContextKey(c, constant.ContextKeyChannelSetting, dto.ChannelSettings{
		BedrockClaudeValidation: enabled,
		PassThroughBodyEnabled:  true,
		Capabilities:            capabilities,
	})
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
		{"server fallback", "", "server-side-fallback-2026-07-01", ""},
		{"server fallback default", `,"fallbacks":"default"`, "server-side-fallback-2026-07-01", ""},
		{"fallback missing beta", `,"fallbacks":"default"`, "", "requires"},
		{"unconfigured substitute", `,"fallbacks":[{"model":"claude-opus-5"}]`, "server-side-fallback-2026-07-01", "substitute"},
		{"binding choices", `,"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":"invalid"}}`, "thinking-binding-controls-2026-08-01", "'error' or 'drop_block'"},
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
		{"server tool", `,"tools":[{"type":"code_execution_20260120","name":"code_execution"}]`, "", ""},
		{"invalid safeguards", `,"safeguards":{"enabled":true}`, "", "array"},
		{"safeguards", `,"safeguards":[{"type":"dangerous_tool_use","classifier_context":{"v":1,"permission_mode":"auto"}}]`, "", ""},
		{"safeguards beta", `,"safeguards":[{"type":"dangerous_tool_use"}]`, "dangerous-tool-use-2026-09-03", ""},
		{"invalid safeguard type", `,"safeguards":[{"type":"not_a_type"}]`, "dangerous-tool-use-2026-09-03", "safeguards[0].type"},
		{"disabled screenshot", `,"tools":[{"type":"computer_toolset_20260801","configs":{"screenshot":{"enabled":false}}}],"tool_choice":{"type":"tool","name":"screenshot"}`, "", "declared tool"},
		{"nested field", `,"tools":[{"type":"bash_20250124","name":"bash","probe":true}]`, "", "unsupported"},
		{"legacy code", `,"tools":[{"type":"code_execution_20250825","name":"code_execution"}]`, "", ""},
		{"invalid schema", `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"x":{"type":"invalid"}}}}}`, "", "schema"},
		{"remote schema", `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object","$ref":"https://example.invalid/test.json"}}}`, "", "schema"},
		{"context edit order", `,"context_management":{"edits":[{"type":"clear_tool_uses_20250919"},{"type":"clear_thinking_20251015"}]}`, "context-management-2025-06-27", "first"},
		{"invalid threshold", `,"context_management":{"edits":[{"type":"compact_20260112","trigger":{"type":"input_tokens","value":49999}}]}`, "compact-2026-01-12", "50000"},
		{"computer and context edits", `,"tools":[{"type":"computer_20251124","name":"computer","display_width_px":800,"display_height_px":600}],"context_management":{"edits":[{"type":"clear_thinking_20251015","keep":{"type":"thinking_turns","value":2}},{"type":"compact_20260112","trigger":{"type":"input_tokens","value":50000}}]}`, "computer-use-2025-11-24,compact-2026-01-12,context-management-2025-06-27", ""},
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
	require.ErrorContains(t, bedrock.ValidateRequest(c, request, nil), "anthropic-version")
	c, _ = messages(t, body, true)
	c.Request.Header.Add("anthropic-version", "2023-06-01")
	_, err = helper.GetAndValidateClaudeRequest(c)
	require.ErrorContains(t, err, "anthropic-version")
	c, _ = messages(t, body, true)
	c.Request.Header.Add("anthropic-beta", "fine-grained-tool-streaming-2025-05-14")
	c.Request.Header.Add("anthropic-beta", "unknown")
	_, err = helper.GetAndValidateClaudeRequest(c)
	require.ErrorContains(t, err, "anthropic-beta")
	for _, id := range []string{"other-model", "claude-", "claude-invalid id"} {
		c, _ = messages(t, strings.Replace(body, "claude-opus-4-8", id, 1), true)
		_, err = helper.GetAndValidateClaudeRequest(c)
		require.ErrorContains(t, err, "model ID")
	}
	c, _ = messages(t, strings.Replace(body, `"max_tokens":100`, `"max_tokens":100,"cache_control":{"type":"ephemeral"}`, 1), true)
	common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAws)
	common.SetContextKey(c, constant.ContextKeyChannelOtherSetting, dto.ChannelOtherSettings{AwsApiType: dto.AwsApiTypeMantle})
	request, err = helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	common.SetContextKey(c, constant.ContextKeyChannelOtherSetting, dto.ChannelOtherSettings{AwsApiType: dto.AwsApiTypeInvokeModel})
	require.NoError(t, bedrock.ValidateRequest(c, request, nil))
}

func onePageDocument() string {
	return pdfWithText("Paris")
}

func pdfWithText(text string) string {
	var b strings.Builder
	b.WriteString("%PDF-1.4\n")
	stream := fmt.Sprintf("BT /F1 12 Tf 72 700 Td <%x> Tj ET", text)
	var offsets []int
	for i, object := range []string{
		"<< /Type /Catalog /Pages 2 0 R >>",
		"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
		"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
		fmt.Sprintf("<< /Length %d >>\nstream\n%s\nendstream", len(stream), stream),
		"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
	} {
		offsets = append(offsets, b.Len())
		fmt.Fprintf(&b, "%d 0 obj\n%s\nendobj\n", i+1, object)
	}
	xref := b.Len()
	b.WriteString("xref\n0 6\n0000000000 65535 f \n")
	for _, off := range offsets {
		fmt.Fprintf(&b, "%010d 00000 n \n", off)
	}
	fmt.Fprintf(&b, "trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n", xref)
	return base64.StdEncoding.EncodeToString([]byte(b.String()))
}

func TestBedrockPDFRelay(t *testing.T) {
	messagesRelayFixture(t)
	const question = "What title is printed on the attached PDF?"
	const unsupported = "PDF documents are not supported"
	const invalid = "invalid PDF content"
	for _, tc := range []struct {
		model, title string
		channel      int
		rejection    string
	}{
		{"claude-opus-4-8", "Annual Survey Results", constant.ChannelTypeAnthropic, ""},
		{"claude-opus-4-7", "Coastal Observation Log", constant.ChannelTypeAws, ""},
		{"claude-sonnet-4-6", "Harbor Schedule", constant.ChannelTypeAnthropic, unsupported},
		{"claude-haiku-5-5", "June Planning Notes", constant.ChannelTypeOpenAI, ""},
		{"claude-custom", "Archive Index", constant.ChannelTypeAnthropic, ""},
		{"claude-sonnet-5", "Research Notes", constant.ChannelTypeAnthropic, invalid},
	} {
		t.Run(tc.model, func(t *testing.T) {
			file := pdfWithText(tc.title)
			body := fmt.Sprintf(`{"model":%q,"max_tokens":128,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":%q}},{"type":"text","text":%q}]}]}`, tc.model, file, question)
			var attempts atomic.Int32
			handler := http.HandlerFunc(func(w http.ResponseWriter, request *http.Request) {
				attempt := attempts.Add(1)
				assert.Empty(t, request.Header.Get("anthropic-beta"))
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(request.Body, &sent))
				raw, err := common.Marshal(sent)
				assert.NoError(t, err)
				wire := ojson.ParseBytes(raw)
				w.Header().Set("Content-Type", "application/json")
				if attempt == 1 && tc.channel != constant.ChannelTypeOpenAI {
					assert.JSONEq(t, ojson.Parse(body).Get("messages").Raw, wire.Get("messages").Raw)
					if tc.rejection != "" {
						w.WriteHeader(http.StatusBadRequest)
						_, _ = fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":%q}}`, tc.rejection)
						return
					}
				} else {
					messages := wire.Get("messages").Array()
					if assert.NotEmpty(t, messages) {
						last := messages[len(messages)-1]
						assert.Equal(t, "user", last.Get("role").Str)
						assert.Contains(t, last.Raw, `Begin attached PDF 1\nPage 1\n`+tc.title+`\nEnd attached PDF 1`)
						assert.Contains(t, last.Raw, question)
						assert.Less(t, strings.Index(last.Raw, tc.title), strings.Index(last.Raw, question))
					}
					assert.NotContains(t, string(raw), file)
				}
				if tc.channel == constant.ChannelTypeOpenAI {
					_, _ = fmt.Fprintf(w, `{"id":"chat_1","object":"chat.completion","model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":51,"completion_tokens":4}}`, tc.model, tc.title)
					return
				}
				_, _ = fmt.Fprintf(w, `{"type":"message","id":"msg_pdf","model":%q,"role":"assistant","content":[{"type":"text","text":%q}],"stop_reason":"end_turn","usage":{"input_tokens":51,"output_tokens":4}}`, tc.model, tc.title)
			})
			c, w := messages(t, body, true)
			var upstream *httptest.Server
			if tc.channel == constant.ChannelTypeAws {
				upstream = httptest.NewTLSServer(handler)
				client := http.DefaultClient
				http.DefaultClient = upstream.Client()
				t.Cleanup(func() { http.DefaultClient = client })
				common.SetContextKey(c, constant.ContextKeyChannelKey, "test-api-key|us-east-1")
				common.SetContextKey(c, constant.ContextKeyChannelOtherSetting, dto.ChannelOtherSettings{AwsApiType: dto.AwsApiTypeMantle})
			} else {
				upstream = httptest.NewServer(handler)
			}
			defer upstream.Close()
			common.SetContextKey(c, constant.ContextKeyChannelType, tc.channel)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			if tc.rejection == unsupported {
				assert.EqualValues(t, 2, attempts.Load())
			} else {
				assert.EqualValues(t, 1, attempts.Load())
			}
			if tc.rejection == invalid {
				require.NotNil(t, apiErr)
				assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
				assert.Empty(t, w.Body.String())
				return
			}
			require.Nil(t, apiErr)
			assert.Equal(t, tc.title, ojson.Parse(w.Body.String()).Get("content.0.text").Str)
		})
	}
}

func TestBedrockContentAndCapabilities(t *testing.T) {
	data := onePageDocument()
	document := `{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + data + `"},"citations":{"enabled":true}}`
	for _, tc := range []struct{ name, model, block, extra, beta, invalid string }{
		{"PDF with citations", "claude-sonnet-4-6", document, "", "", ""},
		{"invalid PDF", "claude-sonnet-4-6", strings.Replace(document, data, "JVBERi0xLjcK", 1), "", "", "PDF"},
		{"structured citations", "claude-opus-4-8", document, `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}`, "", "citations"},
		{"automatic compaction", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"context_management":{"edits":[{"type":"compact_20260112"}]}`, "compact-2026-01-12", ""},
		{"explicit compaction", "claude-opus-5-5", `{"type":"text","text":"hi"}`, `,"compaction":{"type":"summarize"}`, "compact-2026-09-04", ""},
		{"explicit compaction conflicting edits", "claude-opus-5-5", `{"type":"text","text":"hi"}`, `,"compaction":{"type":"summarize"},"context_management":{"edits":[{"type":"clear_thinking_20251015"}]}`, "compact-2026-09-04,context-management-2025-06-27", "cannot be combined"},
		{"signed block position", "claude-opus-5-5", `{"type":"text","text":"hi"},{"type":"compaction","content":"summary","signature":"sig"}`, "", "compact-2026-09-04", "first"},
		{"legacy computer", "claude-sonnet-4-5", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_20250124","name":"computer","display_width_px":1024,"display_height_px":768}]`, "computer-use-2025-01-24", ""},
		{"extended thinking on Opus", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"thinking":{"type":"enabled","budget_tokens":1024}`, "", ""},
		{"adaptive thinking on Haiku", "claude-haiku-4-5", `{"type":"text","text":"hi"}`, `,"thinking":{"type":"adaptive"}`, "", ""},
		{"computer toolset", "claude-opus-5-5", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_toolset_20260801"}]`, "", ""},
		{"computer toolset Opus 4.8", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_toolset_20260801","configs":{"left_click":{"enabled":true}}}]`, "", ""},
		{"computer toolset older model", "claude-sonnet-4-6", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_toolset_20260801"}]`, "", ""},
		{"explicit compaction Opus 4.8", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"compaction":{"type":"summarize"}`, "compact-2026-09-04", ""},
		{"explicit compaction Sonnet 4.6", "claude-sonnet-4-6", `{"type":"text","text":"hi"}`, `,"compaction":{"type":"summarize"}`, "compact-2026-09-04", ""},
		{"legacy computer on Opus", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_20250124","name":"computer","display_width_px":100,"display_height_px":100}]`, "computer-use-2025-01-24", ""},
		{"wrong computer beta", "claude-opus-4-8", `{"type":"text","text":"hi"}`, `,"tools":[{"type":"computer_20250124","name":"computer","display_width_px":100,"display_height_px":100}]`, "computer-use-2025-11-24", "computer"},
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

func TestBedrockSharedClaudeCapabilities(t *testing.T) {
	const body = `{"model":%q,"max_tokens":2048,"messages":[{"role":"user","content":"hi"},{"role":"system","content":"continue"}],
		"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh"},"temperature":0,
		"tools":[{"type":"computer_toolset_20260801"},{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"}],
		"context_management":{"edits":[{"type":"compact_20260112"}]}}`
	const compact = `{"model":%q,"max_tokens":2048,"messages":[{"role":"user","content":"hi"}],"compaction":{"type":"summarize"}}`
	for _, id := range []string{"claude-3-5-haiku-20241022", "claude-3-7-sonnet", "claude-opus-4-8", "global.anthropic.claude-sonnet-4-6-v1:0", "claude-haiku-5-5", "claude-custom"} {
		t.Run(id, func(t *testing.T) {
			_, _, check, req := localMessages(t, fmt.Sprintf(body, id), "compact-2026-01-12,tool-search-tool-2025-10-19")
			require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
			assert.Contains(t, req.GetStringSystem(), "left_click")
			assert.Contains(t, req.GetStringSystem(), "tool_search_tool_regex")
			assert.Contains(t, req.GetStringSystem(), "xhigh")
			require.NotNil(t, req.Temperature)
			assert.Zero(t, *req.Temperature)

			c, w, check, req := localMessages(t, fmt.Sprintf(compact, id), "compact-2026-09-04")
			require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
			replyText(t, c, req.Model, "summary")
			require.NoError(t, check.Finish(&dto.Usage{}))
			assert.Equal(t, "compaction", ojson.Parse(w.Body.String()).Get("stop_reason").Str)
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
				assert.Empty(t, req.Header.Get("Anthropic-Beta"))
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				for _, name := range []string{"output_config", "cache_control", "thinking", "context_management"} {
					assert.NotContains(t, sent, name)
				}
				assert.Contains(t, fmt.Sprint(sent), "JSON schema")
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tc.response))
			}))
			defer upstream.Close()
			c, w := messages(t, `{"model":"claude-opus-4-8","max_tokens":100,"messages":[{"role":"user","content":"hello"}],"cache_control":{"type":"ephemeral"},"thinking":{"type":"adaptive"},"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},"context_management":{"edits":[]}}`, true)
			c.Request.Header.Set("Anthropic-Beta", "structured-outputs-2025-11-13")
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
			assert.Equal(t, "structured-outputs-2025-11-13", c.Request.Header.Get("Anthropic-Beta"))
			assert.Nil(t, bedrock.Current(c))
		})
	}
}

const safeguardsBeta = "dangerous-tool-use-2026-09-03"
const safeguardsRequest = `{"model":%q,"max_tokens":128,"stream":%t,"messages":[{"role":"user","content":"Check the weather"}],"tools":[{"name":"weather","input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"weather"},"safeguards":[{"type":"dangerous_tool_use","classifier_context":{"v":1,"permission_mode":"auto"}}]}`

func TestBedrockSafeguardsForwarding(t *testing.T) {
	for i, model := range []string{"claude-opus-4-8", "claude-sonnet-5-5", "claude-haiku-4-5", "claude-mythos-5-2", "claude-fable-5-2"} {
		t.Run(model, func(t *testing.T) {
			body := fmt.Sprintf(safeguardsRequest, model, true)
			if i == 1 {
				body = strings.Replace(body, `"messages":[`, `"messages":[{"role":"user","content":"Paris?"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_previous","name":"weather","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_previous","content":"sunny"}]},`, 1)
			}
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				calls.Add(1)
				assert.Equal(t, "/v1/messages", req.URL.Path)
				assert.Equal(t, "prompt-caching-2024-07-31,"+safeguardsBeta, req.Header.Get("anthropic-beta"))
				var sent common.RawMessage
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				wire := ojson.ParseBytes(sent)
				for _, key := range []string{"model", "messages", "tools", "tool_choice", "safeguards", "stream"} {
					assert.JSONEq(t, ojson.Get(body, key).Raw, wire.Get(key).Raw, key)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"invalid_request_error","message":"unsupported anthropic-beta dangerous-tool-use-2026-09-03"}}`)
			}))
			defer upstream.Close()
			c, _ := messages(t, body, true)
			c.Request.Header.Add("anthropic-beta", "prompt-caching-2024-07-31")
			if i != 0 {
				c.Request.Header.Add("anthropic-beta", safeguardsBeta)
			}
			before := c.Request.Header.Clone()
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, model)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			require.ErrorContains(t, apiErr, "unsupported anthropic-beta")
			assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
			assert.EqualValues(t, 1, calls.Load())
			assert.Equal(t, before, c.Request.Header)
		})
	}
}

func TestBedrockSafeguardedEmptyTurn(t *testing.T) {
	messagesRelayFixture(t)
	const choice = `{"type":"tool","name":"weather"}`
	const review = `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_checked":{"type":"evaluated","outcome":"flagged"}}},"review_id":9007199254740993}]`
	for _, tc := range []struct {
		model, selection, stop, results string
		stream, retry, emptyAgain       bool
	}{
		{"claude-opus-4-8", choice, "end_turn", "[]", true, true, false},
		{"claude-sonnet-5-5", `{"type":"any"}`, "end_turn", "[]", false, true, false},
		{"claude-haiku-4-5", `{"type":"auto"}`, "end_turn", "[]", true, true, false},
		{"claude-mythos-5-2", choice, "end_turn", "[]", true, true, true},
		{"claude-fable-5-2", choice, "refusal", "[]", true, false, false},
		{"claude-opus-5", choice, "max_tokens", "[]", true, false, false},
		{"claude-sonnet-4-6", `{"type":"none"}`, "end_turn", "[]", true, false, false},
		{"claude-custom", choice, "end_turn", review, true, false, false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			body := strings.Replace(fmt.Sprintf(safeguardsRequest, tc.model, tc.stream), choice, tc.selection, 1)
			var calls atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				call := calls.Add(1)
				var sent common.RawMessage
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				wire := ojson.ParseBytes(sent)
				for _, key := range []string{"model", "messages", "tools", "tool_choice", "safeguards"} {
					assert.JSONEq(t, ojson.Get(body, key).Raw, wire.Get(key).Raw, key)
				}
				assert.Equal(t, safeguardsBeta, req.Header.Get("anthropic-beta"))
				assert.Equal(t, call == 1 && tc.stream, wire.Get("stream").Bool())
				if call == 1 && tc.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "event: message_start\ndata: %s\n\n", strings.Replace(fineToolStart, "claude-opus-4-8", tc.model, 1))
					_, _ = fmt.Fprintf(w, "event: message_delta\ndata: "+`{"type":"message_delta","delta":{"stop_reason":%q,"stop_details":null,"safeguard_results":%s},"usage":{"output_tokens":1}}`+"\n\n", tc.stop, tc.results)
					_, _ = fmt.Fprint(w, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
					return
				}
				w.Header().Set("Content-Type", "application/json")
				if call == 1 || tc.emptyAgain {
					_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","model":%q,"id":"msg_empty","content":[],"stop_reason":"end_turn","safeguard_results":[],"usage":{"input_tokens":504,"output_tokens":1}}`, tc.model)
					return
				}
				_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","model":%q,"id":"msg_checked","content":[{"type":"tool_use","id":"toolu_checked","name":"weather","input":{"city":"Paris"}}],"stop_reason":"tool_use","safeguard_results":%s,"usage":{"input_tokens":20,"output_tokens":13}}`, tc.model, review)
			}))
			defer upstream.Close()
			c, w := messages(t, body, true)
			c.Request.Header.Set("anthropic-beta", safeguardsBeta)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			result := w.Body.String()
			if !tc.retry {
				require.Nil(t, apiErr)
				assert.EqualValues(t, 1, calls.Load())
				assert.Contains(t, result, `"stop_reason":"`+tc.stop+`"`)
				assert.Contains(t, result, tc.results)
				return
			}
			require.EqualValues(t, 2, calls.Load())
			if tc.emptyAgain {
				require.ErrorContains(t, apiErr, "required tool")
				assert.True(t, types.IsSkipRetryError(apiErr))
				assert.Empty(t, result)
				return
			}
			require.Nil(t, apiErr)
			assert.Contains(t, result, `"id":"toolu_checked"`)
			assert.Equal(t, 1, strings.Count(result, review))
			assert.Contains(t, result, `"stop_reason":"tool_use"`)
			assert.NotContains(t, result, `"safeguard_results":[]`)
			if tc.stream {
				assert.Equal(t, 1, strings.Count(result, "event: message_start"))
				assert.Equal(t, 1, strings.Count(result, "event: message_stop"))
				assert.NotContains(t, result, "msg_a")
				assert.Equal(t, "Paris", streamedToolInput(t, result).Get("city").Str)
			}
		})
	}
}

func TestBedrockSafeguardsRejectLocalConversion(t *testing.T) {
	var calls atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer upstream.Close()
	const model = "claude-opus-5-5"
	c, _ := messages(t, fmt.Sprintf(safeguardsRequest, model, false), true)
	c.Request.Header.Set("anthropic-beta", safeguardsBeta)
	common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeOpenAI)
	common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
	common.SetContextKey(c, constant.ContextKeyOriginalModel, model)
	req, err := helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
	require.ErrorContains(t, apiErr, "safeguards")
	assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
	assert.Zero(t, calls.Load())
}

func TestBedrockSafeguardResults(t *testing.T) {
	const model = "claude-sonnet-4-6"
	const results = `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_real":{"type":"evaluated","outcome":"flagged"}}},"review_id":9007199254740993}]`
	const reply = `{"type":"message","role":"assistant","model":"claude-sonnet-4-6","id":"msg_test","content":[{"type":"tool_use","id":"toolu_real","name":"weather","input":{}}],"stop_reason":"tool_use","safeguard_results":` + results + `,"usage":{"input_tokens":17,"output_tokens":5}}`
	for _, stream := range []bool{false, true} {
		c, w, check, req := localMessages(t, fmt.Sprintf(safeguardsRequest, model, stream), safeguardsBeta)
		require.True(t, check.CanRelayMessages(req))
		service.IOCopyBytesGracefully(c, nil, []byte(reply))
		if stream {
			require.NoError(t, check.Emit(func(event string, data []byte) error {
				return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: event}, string(data))
			}))
			assert.Contains(t, w.Body.String(), `"id":"toolu_real"`)
			_, after, ok := strings.Cut(w.Body.String(), "event: message_delta\ndata: ")
			require.True(t, ok)
			delta, _, _ := strings.Cut(after, "\n")
			assert.Equal(t, results, ojson.Get(delta, "delta.safeguard_results").Raw)
		} else {
			assert.JSONEq(t, reply, w.Body.String())
		}
		require.NoError(t, check.Finish(&dto.Usage{}))
	}
}

func TestBedrockSafeguardsNativeStream(t *testing.T) {
	for _, reason := range []string{"refusal", "tool_use"} {
		t.Run(reason, func(t *testing.T) {
			const model = "claude-opus-4-8"
			c, w, check, _ := localMessages(t, fmt.Sprintf(safeguardsRequest, model, true), safeguardsBeta)
			info := &relaycommon.RelayInfo{RelayFormat: types.RelayFormatClaude, ChannelMeta: &relaycommon.ChannelMeta{UpstreamModelName: model}}
			stream := claude.NewStream(c, info)
			require.Nil(t, stream.HandleData(c, info, fineToolStart))
			require.Nil(t, stream.HandleData(c, info, `{"type":"ping"}`))
			delta := `{"stop_reason":"refusal","stop_sequence":null}`
			if reason == "tool_use" {
				require.Nil(t, stream.HandleData(c, info, `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_real","name":"weather","input":{}}}`))
				require.Nil(t, stream.HandleData(c, info, `{"type":"content_block_stop","index":0}`))
				delta = `{"stop_reason":"tool_use","safeguard_results":[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_real":{"type":"evaluated","outcome":"not_flagged"}}}}]}`
			}
			require.Nil(t, stream.HandleData(c, info, `{"type":"message_delta","delta":`+delta+`,"usage":{"output_tokens":52}}`))
			require.Nil(t, stream.HandleData(c, info, `{"type":"message_stop"}`))
			require.NoError(t, check.Finish(stream.Usage))
			assert.Contains(t, w.Body.String(), delta)
			if reason == "refusal" {
				assert.NotContains(t, w.Body.String(), "safeguard_results")
				assert.NotContains(t, w.Body.String(), "tool_use")
			} else {
				assert.Contains(t, w.Body.String(), `"id":"toolu_real"`)
			}
		})
	}
}

func TestBedrockClaudeNativeAndFallback(t *testing.T) {
	const beta = "structured-outputs-2025-11-13"
	const body = `{"model":"claude-opus-4-8","max_tokens":800,"stream":true,"system":[{"type":"text","text":"contract","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"adaptive"},"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}}`
	for _, tc := range []struct {
		firstError string
		attempts   int
	}{
		{"unsupported field output_config", 2},
		{"invalid input length", 1},
	} {
		t.Run(tc.firstError, func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				raw, err := common.Marshal(sent)
				assert.NoError(t, err)
				wire := ojson.ParseBytes(raw)
				message := tc.firstError
				if attempts.Add(1) == 1 {
					assert.Equal(t, beta, req.Header.Get("anthropic-beta"))
					assert.True(t, wire.Get("stream").Bool())
					assert.Equal(t, "text/event-stream", req.Header.Get("Accept"))
					assert.Equal(t, "identity", req.Header.Get("Accept-Encoding"))
					assert.Equal(t, "ephemeral", wire.Get("system.0.cache_control.type").Str)
					assert.Equal(t, "object", wire.Get("output_config.format.schema.type").Str)
					assert.Equal(t, "Hi", wire.Get("messages.0.content").Str)
				} else {
					message = "unsupported field output_config"
					assert.Empty(t, req.Header.Get("anthropic-beta"))
					assert.False(t, wire.Get("output_config").Exists())
					assert.True(t, wire.Get("stream").Bool())
					assert.Contains(t, wire.Get("system").Str, "JSON schema")
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":%q}}`, message)
			}))
			defer upstream.Close()
			c, w := messages(t, body, true)
			c.Request.Header.Set("anthropic-beta", beta)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
			request, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			info := relaycommon.GenRelayInfoClaude(c, request)
			apiErr := relay.ClaudeHelper(c, info)
			require.NotNil(t, apiErr)
			assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
			assert.Equal(t, tc.attempts, int(attempts.Load()))
			assert.Empty(t, w.Header().Get("X-New-API-Upstream-Format"))
			assert.NotContains(t, w.Header().Get("Access-Control-Expose-Headers"), "X-New-API-")
			assert.Empty(t, w.Header().Get("X-New-API-Prompt-Cache"))
			assert.Equal(t, bedrock.ErrorTypeValidation, w.Header().Get("x-amzn-ErrorType"))
			assert.Empty(t, w.Body.String())
			assert.True(t, info.IsStream)
			assert.Equal(t, beta, c.Request.Header.Get("anthropic-beta"))
		})
	}
}

func localMessages(t *testing.T, body, beta string) (*gin.Context, *httptest.ResponseRecorder, *bedrock.Response, *dto.ClaudeRequest) {
	t.Helper()
	c, recorder := messages(t, body, true)
	if beta != "" {
		c.Request.Header.Set("Anthropic-Beta", beta)
	}
	request, err := helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	check := bedrock.Begin(c, request.Model, request.IsStream(c.Request))
	check.Observe(42, 77, time.Now())
	attempt, err := common.DeepCopy(request)
	require.NoError(t, err)
	return c, recorder, check, attempt
}

func replyText(t *testing.T, c *gin.Context, model, text string) {
	t.Helper()
	raw, err := common.Marshal(text)
	require.NoError(t, err)
	service.IOCopyBytesGracefully(c, nil, fmt.Appendf(nil, `{"id":"msg_a","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":%s}],"stop_reason":"end_turn","usage":{"input_tokens":30,"output_tokens":7}}`, model, raw))
}

func TestLocalBedrockCompaction(t *testing.T) {
	const beta = "compact-2026-09-04"
	c, w, check, req := localMessages(t, `{"model":"claude-opus-5-5","max_tokens":2000,"stream":true,"messages":[{"role":"user","content":"hi"}],"compaction":{"type":"summarize","instructions":"Keep names"}}`, beta)
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.True(t, req.IsStream(c.Request))
	assert.Empty(t, req.Compaction)
	assert.Contains(t, req.Messages[len(req.Messages)-1].Content, "Keep names")
	replyText(t, c, req.Model, "summary")
	assert.Empty(t, w.Body.String())
	require.NotEmpty(t, check.Buffered)
	var events []string
	require.NoError(t, check.Emit(func(event string, data []byte) error {
		events = append(events, event)
		return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: event}, string(data))
	}))
	usage := &dto.Usage{PromptTokens: 30, CompletionTokens: 7, TotalTokens: 37}
	before := *usage
	require.NoError(t, check.Finish(usage))
	assert.Equal(t, before, *usage)
	assert.Equal(t, []string{"message_start", "content_block_start", "content_block_stop", "message_delta", "message_stop"}, events)
	assert.Contains(t, w.Body.String(), "local_v1.")
	wire := ojson.ParseBytes(check.Buffered)
	assert.Equal(t, "compaction", wire.Get("stop_reason").Str)
	assert.Equal(t, int64(30), wire.Get("usage.iterations.0.input_tokens").Int())
	block := wire.Get("content.0").Raw
	for _, tamper := range []bool{false, true} {
		b := block
		if tamper {
			b = strings.Replace(b, "summary", "forged", 1)
		}
		_, _, next, continuation := localMessages(t, fmt.Sprintf(`{"model":"claude-opus-5-5","max_tokens":2000,"messages":[{"role":"user","content":[%s,{"type":"text","text":"continue"}]}]}`, b), beta)
		err := next.Prepare(continuation, 30, requestplugin.PDFTextPages)
		if tamper {
			require.ErrorContains(t, err, "signature")
		} else {
			require.NoError(t, err)
			assert.Contains(t, continuation.Messages[0].Content, "summary")
		}
	}
}

func TestBedrockLocalStreamingSummary(t *testing.T) {
	const body = `{"model":"claude-sonnet-4-6","max_tokens":4096,"stream":true,"thinking":{"type":"adaptive","display":"summarized"},"messages":[{"role":"user","content":"2+2?"}]}`
	c, w, check, req := localMessages(t, body, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	require.True(t, req.IsStream(c.Request))
	helper.SetEventStreamHeaders(c)
	start := `{"type":"message_start","message":{"id":"msg_z","type":"message","model":"claude-sonnet-4-6","role":"assistant","content":[],"usage":{"input_tokens":12,"output_tokens":0}}}`
	require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_start"}, start))
	assert.True(t, w.Flushed)
	assert.Contains(t, w.Body.String(), "msg_z")
	events := []string{
		`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"{\"public_summary\":\"Addition\","}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\"answer\":\"4\"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":9}}`,
		`{"type":"message_stop"}`,
	}
	for _, event := range events {
		kind := ojson.Parse(event).Get("type").Str
		require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: kind}, event))
	}
	require.NoError(t, check.Emit(func(kind string, data []byte) error {
		return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: kind}, string(data))
	}))
	require.NoError(t, check.Finish(&dto.Usage{}))
	wire := w.Body.String()
	assert.Equal(t, 1, strings.Count(wire, "event: message_start"))
	assert.Equal(t, 1, strings.Count(wire, "event: message_stop"))
	assert.Contains(t, wire, `"thinking":"Addition"`)
	assert.Contains(t, wire, "signature_delta")
	assert.Contains(t, wire, `"text":"4"`)
	assert.NotContains(t, wire, "public_summary")
}

func TestBedrockLocalExecution(t *testing.T) {
	const body = `{"model":"claude-sonnet-4-6","max_tokens":512,"messages":[{"role":"user","content":"calculate"}],"tools":[{"type":%q,"name":"code_execution"}]}`
	for _, tc := range []struct{ version, command, expected string }{
		{"code_execution_20250825", "echo $((6*7))", "42\n"},
		{"code_execution_20260120", "echo $((8*(3+4)))", "56\n"},
		{"code_execution_20260120", "echo $((4/0))", ""},
		{"code_execution_20250825", "echo hello", ""},
	} {
		c, w, check, req := localMessages(t, fmt.Sprintf(body, tc.version), "")
		require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
		nonce := regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(req.GetStringSystem())
		require.Len(t, nonce, 2)
		replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"code_execution","input":{"command":%q}}`, nonce[1], tc.command))
		require.NoError(t, check.Finish(&dto.Usage{}))
		wire := ojson.Parse(w.Body.String())
		assert.Equal(t, "pause_turn", wire.Get("stop_reason").Str)
		assert.Equal(t, "bash_code_execution", wire.Get("content.0.name").Str)
		assert.Equal(t, wire.Get("content.0.id").Str, wire.Get("content.1.tool_use_id").Str)
		if tc.expected == "" {
			assert.Equal(t, "unavailable", wire.Get("content.1.content.error_code").Str)
		} else {
			assert.Equal(t, tc.expected, wire.Get("content.1.content.stdout").Str)
			assert.Equal(t, "0", wire.Get("content.1.content.return_code").Raw)
		}
	}
}

func TestBedrockDefaultFallback(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-haiku-4-5","max_tokens":50,"messages":[{"role":"user","content":"question"}],"fallbacks":"default"}`, "server-side-fallback-2026-07-01")
	require.False(t, check.CanRelayMessages(req))
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	service.IOCopyBytesGracefully(c, nil, []byte(`{"id":"msg_1","type":"message","model":"claude-haiku-4-5","role":"assistant","content":[],"stop_reason":"refusal","usage":{"input_tokens":7,"output_tokens":0}}`))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, "refusal", ojson.Parse(w.Body.String()).Get("stop_reason").Str)
}

func TestBedrockNativeFirstEvent(t *testing.T) {
	c, w, check, req := localMessages(t, fmt.Sprintf(`{"model":"claude-opus-4-8","max_tokens":512,"stream":true,"cache_control":{"type":"ephemeral"},"thinking":{"type":"adaptive"},"messages":[{"role":"user","content":%q}]}`, strings.Repeat("continue ", 500)), "")
	require.True(t, check.CanRelayMessages(req))
	require.NoError(t, check.CachePrefixes())
	assert.NotEqual(t, "below-minimum", check.LocalCacheStatus())
	common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
	common.SetContextKey(c, constant.ContextKeyOriginalModel, req.Model)
	info := relaycommon.GenRelayInfoClaude(c, req)
	info.InitChannelMeta(c)
	helper.SetEventStreamHeaders(c)
	stream := claude.NewStream(c, info)
	start := `{"type":"message_start","message":{"id":"msg_1","model":"claude-opus-4-8","type":"message","role":"assistant","content":[],"usage":{"input_tokens":7,"output_tokens":0,"cache_read_input_tokens":2048,"cache_creation_input_tokens":1024}}}`
	require.Nil(t, stream.HandleData(c, info, start))
	assert.True(t, w.Flushed)
	assert.Contains(t, w.Body.String(), "event: message_start")
	assert.Contains(t, w.Body.String(), `"cache_read_input_tokens":2048`)
	assert.Contains(t, w.Body.String(), `"cache_creation_input_tokens":1024`)
	assert.Contains(t, w.Body.String(), `"input_tokens":7`)
	assert.Empty(t, w.Header().Get("X-New-API-Received-Input-Tokens"))
	assert.Empty(t, w.Header().Get("X-New-API-First-Event-Ms"))
	assert.Contains(t, w.Header().Get("Cache-Control"), "no-transform")
	assert.NotContains(t, w.Body.String(), "local_prefix_estimate")
	assert.NotContains(t, w.Body.String(), "text_delta")
}

func TestBedrockThinkingModes(t *testing.T) {
	const body = `{"model":%q,"max_tokens":100,"thinking":{"type":%q},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]}`
	for _, tc := range []struct {
		model, accepted string
	}{
		{"claude-opus-5-5", ""},
		{"claude-sonnet-5-5", "between_tools"},
		{"claude-haiku-5-5", "disabled"},
		{"claude-opus-5", "disabled"},
		{"claude-sonnet-5", "disabled"},
		{"claude-opus-4-8", "disabled"},
		{"claude-opus-4-7", "disabled"},
		{"claude-opus-4-6", "disabled"},
		{"claude-sonnet-4-6", "disabled"},
		{"claude-haiku-4-5-20251001", "disabled"},
		{"claude-3-7-sonnet-20250219", "disabled"},
		{"claude-fable-5", ""},
		{"claude-fable-5-1", ""},
		{"claude-fable-5-2", ""},
		{"claude-mythos-preview", ""},
		{"claude-mythos-5", ""},
		{"claude-mythos-5-1", ""},
		{"claude-mythos-5-2", ""},
		{"global.anthropic.claude-sonnet-5-5-v1:0", "between_tools"},
		{"us.anthropic.claude-opus-5-5", ""},
		{"claude-sonnet-5-5-low", "between_tools"},
	} {
		for _, mode := range []string{"disabled", "between_tools"} {
			t.Run(tc.model+"/"+mode, func(t *testing.T) {
				c, _ := messages(t, fmt.Sprintf(body, tc.model, mode), true)
				req, err := helper.GetAndValidateClaudeRequest(c)
				if tc.accepted == mode {
					require.NoError(t, err)
					require.NotNil(t, req.Thinking)
					assert.Equal(t, mode, req.Thinking.Type)
					return
				}
				var apiErr *types.NewAPIError
				require.ErrorAs(t, err, &apiErr)
				assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
				assert.True(t, types.IsSkipRetryError(apiErr))
				wire := apiErr.ToClaudeError()
				assert.Equal(t, bedrock.ErrorTypeValidation, wire.Type)
				assert.Contains(t, wire.Message, "thinking.type."+mode)
			})
		}
	}
}

func TestBedrockThinkingOffEffort(t *testing.T) {
	for _, tc := range []struct {
		model, mode, effort, turn, wantError string
	}{
		{"claude-sonnet-5-5", "between_tools", "high", "high", ""},
		{"claude-sonnet-5-5", "between_tools", "xhigh", "", "effort"},
		{"claude-sonnet-5-5", "between_tools", "medium", "low", "cannot change"},
		{"claude-haiku-5-5", "disabled", "max", "", "effort"},
		{"claude-haiku-5-5", "disabled", "", "medium", ""},
		{"claude-haiku-5-5", "disabled", "", "high", "cannot change"},
		{"claude-opus-5", "disabled", "xhigh", "", "effort"},
		{"claude-opus-5", "disabled", "high", "", ""},
		{"claude-sonnet-5", "disabled", "max", "", ""},
		{"claude-opus-4-8", "disabled", "max", "", ""},
	} {
		t.Run(tc.model+"/"+tc.effort+"/"+tc.turn, func(t *testing.T) {
			var top, turn string
			if tc.effort != "" {
				top = fmt.Sprintf(`,"output_config":{"effort":%q}`, tc.effort)
			}
			if tc.turn != "" {
				turn = fmt.Sprintf(`,{"role":"system","content":[],"output_config":{"effort":%q}}`, tc.turn)
			}
			body := fmt.Sprintf(`{"model":%q,"max_tokens":100,"stream":true,"thinking":{"type":%q}%s,"messages":[{"role":"user","content":"hello"}%s]}`, tc.model, tc.mode, top, turn)
			c, _ := messages(t, body, true)
			c.Request.Header.Set("anthropic-beta", "mid-conversation-output-config-2026-07-01")
			_, err := helper.GetAndValidateClaudeRequest(c)
			if tc.wantError != "" {
				require.ErrorContains(t, err, tc.wantError)
				return
			}
			require.NoError(t, err)
		})
	}
}

func TestBedrockNativeThinkingOff(t *testing.T) {
	for _, tc := range []struct{ model, mode string }{
		{"claude-sonnet-5-5", "between_tools"},
		{"claude-opus-4-8", "disabled"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				attempts.Add(1)
				var sent dto.ClaudeRequest
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				assert.Equal(t, &dto.Thinking{Type: tc.mode}, sent.Thinking)
				assert.Equal(t, "low", sent.GetEfforts())
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusBadRequest)
				_, _ = fmt.Fprintf(w, `{"type":"error","error":{"type":"invalid_request_error","message":"unsupported thinking.type.%s"}}`, tc.mode)
			}))
			defer upstream.Close()
			body := fmt.Sprintf(`{"model":%q,"max_tokens":100,"thinking":{"type":%q},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]}`, tc.model, tc.mode)
			c, _ := messages(t, body, true)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			require.NotNil(t, apiErr)
			assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
			assert.EqualValues(t, 1, attempts.Load())
		})
	}
}

func TestBedrockBetweenToolsWithoutTools(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-sonnet-5-5","max_tokens":100,"thinking":{"type":"between_tools"},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]}`, "")
	require.True(t, check.CanRelayMessages(req))
	require.NoError(t, check.Prepare(req, 1, requestplugin.PDFTextPages))
	require.NotNil(t, req.Thinking)
	assert.Equal(t, "between_tools", req.Thinking.Type)
	replyText(t, c, req.Model, "OK")
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.JSONEq(t, `[{"type":"text","text":"OK"}]`, ojson.Parse(w.Body.String()).Get("content").Raw)
}

func TestBedrockFencedJSON(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":512,"messages":[{"role":"user","content":"answer"}],"output_config":{"format":{"type":"json_schema","schema":{"type":"object","required":["answer"],"properties":{"answer":{"type":"integer"}}}}}}`, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	replyText(t, c, req.Model, "```json\n{\"answer\":42}\n```")
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.JSONEq(t, `{"answer":42}`, ojson.Parse(w.Body.String()).Get("content.0.text").Str)
}

func TestLocalBedrockTools(t *testing.T) {
	const tools = `"tools":[{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"},{"name":"find_city","input_schema":{"type":"object"},"defer_loading":true}]`
	const beta = "tool-search-tool-2025-10-19"
	c, w, check, req := localMessages(t, `{"model":"claude-sonnet-4-6","max_tokens":2048,"messages":[{"role":"user","content":"find cities"}],`+tools+`}`, beta)
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Empty(t, req.Tools)
	assert.NotContains(t, req.GetStringSystem(), "find_city")
	nonce := regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(req.GetStringSystem())
	require.Len(t, nonce, 2)
	replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"tool_search_tool_regex","input":{"query":"find_c.*"}}`, nonce[1]))
	require.NoError(t, check.Finish(&dto.Usage{}))
	wire := ojson.Parse(w.Body.String())
	assert.Equal(t, "pause_turn", wire.Get("stop_reason").Str)
	assert.Equal(t, "find_city", wire.Get("content.1.content.tool_references.0.tool_name").Str)
	c, w, check, req = localMessages(t, fmt.Sprintf(`{"model":"claude-sonnet-4-6","max_tokens":2048,"messages":[{"role":"user","content":"find cities"},{"role":"assistant","content":%s},{"role":"user","content":"continue"}],%s}`, wire.Get("content").Raw, tools), beta)
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Contains(t, req.GetStringSystem(), "find_city")
	nonce = regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(req.GetStringSystem())
	require.Len(t, nonce, 2)
	replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"find_city","input":{}}`, nonce[1]))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, "tool_use", ojson.Parse(w.Body.String()).Get("stop_reason").Str)
	assert.Equal(t, "find_city", ojson.Parse(w.Body.String()).Get("content.0.name").Str)
}

func TestLocalBedrockNamedSearch(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":512,"messages":[{"role":"user","content":"use get_forecast in Paris"}],"tools":[{"type":"tool_search_tool_regex_20251119","name":"tool_search_tool_regex"},{"name":"get_forecast","defer_loading":true,"input_schema":{"type":"object"}},{"name":"other_action","defer_loading":true,"input_schema":{"type":"object"}}]}`, "tool-search-tool-2025-10-19")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Contains(t, req.GetStringSystem(), "get_forecast")
	assert.NotContains(t, req.GetStringSystem(), "other_action")
	nonce := regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(req.GetStringSystem())
	require.Len(t, nonce, 2)
	replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"get_forecast","input":{"city":"Paris"}}`, nonce[1]))
	require.NoError(t, check.Finish(&dto.Usage{}))
	wire := ojson.Parse(w.Body.String())
	assert.Equal(t, "server_tool_use", wire.Get("content.0.type").Str)
	assert.Equal(t, wire.Get("content.0.id").Str, wire.Get("content.1.tool_use_id").Str)
	assert.Equal(t, "get_forecast", wire.Get("content.1.content.tool_references.0.tool_name").Str)
	assert.Equal(t, "Paris", wire.Get("content.2.input.city").Str)
	assert.Equal(t, "tool_use", wire.Get("stop_reason").Str)
}

func TestLocalDeferredDescriptionSearch(t *testing.T) {
	for _, tc := range []struct{ kind, beta, call string }{
		{"tool_search_tool_bm25", "tool-search-tool-2025-10-19", "tool_search_tool_bm25"},
		{"tool_search_tool_regex", "", "search_web"},
	} {
		t.Run(tc.kind, func(t *testing.T) {
			tools := []any{map[string]any{"type": tc.kind + "_20251119", "name": tc.kind}}
			for i := range 40 {
				tools = append(tools, map[string]any{"name": fmt.Sprintf("calendar_%d", i), "description": "Schedule a meeting", "input_schema": map[string]string{"type": "object"}, "defer_loading": true})
			}
			tools = append(tools, map[string]any{"name": "lookup_preference", "description": "Get the favorite ice cream flavor of Zorblatt, the space hamster", "defer_loading": true, "input_schema": map[string]string{"type": "object"}})
			data, err := common.Marshal(tools)
			require.NoError(t, err)
			c, w, check, req := localMessages(t, fmt.Sprintf(`{"model":"claude-opus-4-8","max_tokens":512,"messages":[{"role":"user","content":"What ice cream does Zorblatt like?"}],"tools":%s}`, data), tc.beta)
			require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
			typed := check.ClientTools(req)
			require.NotNil(t, typed)
			require.Len(t, typed.GetTools(), 1)
			assert.Equal(t, "lookup_preference", typed.GetTools()[0].(map[string]any)["name"])
			replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"Search the web","input":{"query":"Zorblatt the space hamster favorite ice cream flavor"}}`, tc.call))
			require.NoError(t, check.Finish(&dto.Usage{}))
			wire := ojson.Parse(w.Body.String())
			assert.Equal(t, "pause_turn", wire.Get("stop_reason").Str)
			assert.Equal(t, tc.kind, wire.Get("content.0.name").Str)
			assert.Equal(t, "lookup_preference", wire.Get("content.1.content.tool_references.0.tool_name").Str)
			assert.Equal(t, wire.Get("content.0.id").Str, wire.Get("content.1.tool_use_id").Str)
			assert.NotContains(t, w.Body.String(), "search_web")
		})
	}
}

func TestBedrockForcedComputerTool(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":512,"messages":[{"role":"user","content":"take a screenshot"}],"tools":[{"type":"computer_toolset_20260801"}],"tool_choice":{"type":"tool","name":"screenshot"}}`, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	typed := check.ClientTools(req)
	require.NotNil(t, typed)
	data, err := common.Marshal(typed)
	require.NoError(t, err)
	wire := ojson.ParseBytes(data)
	assert.Equal(t, "screenshot", wire.Get("tools.0.name").Str)
	assert.Equal(t, "object", wire.Get("tools.0.input_schema.type").Str)
	assert.Equal(t, "screenshot", wire.Get("tool_choice.name").Str)
	assert.False(t, wire.Get("system").Exists())
	service.IOCopyBytesGracefully(c, nil, []byte(`{"type":"message","role":"assistant","model":"claude-opus-4-8","id":"msg_1","content":[{"type":"tool_use","id":"toolu_a","name":"screenshot","input":{}}],"stop_reason":"tool_use","usage":{"input_tokens":10,"output_tokens":2}}`))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, "computer", ojson.Parse(w.Body.String()).Get("content.0.toolset_name").Str)
}

func TestBedrockComputerToolRecovery(t *testing.T) {
	messagesRelayFixture(t)
	for _, tc := range []struct {
		model, choice, member string
		stream                bool
	}{
		{"claude-sonnet-4-6", `{"type":"tool","name":"screenshot"}`, "screenshot", false},
		{"claude-haiku-4-5-20251001", `{"type":"any"}`, "cursor_position", true},
		{"claude-opus-5-5", `{"type":"tool","name":"cursor_position"}`, "cursor_position", false},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				raw, err := common.Marshal(sent)
				assert.NoError(t, err)
				wire := ojson.ParseBytes(raw)
				assert.Equal(t, tc.model, wire.Get("model").Str)
				assert.Empty(t, req.Header.Get("anthropic-beta"))
				assert.NotContains(t, string(raw), `"name":"left_click"`)
				if attempts.Add(1) == 2 {
					sendToolAnswer(t, w, wire, tc.member, gin.H{})
					return
				}
				assert.JSONEq(t, tc.choice, wire.Get("tool_choice").Raw)
				assert.Contains(t, wire.Get("tools").Raw, `"name":"`+tc.member+`"`)
				if tc.stream {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: %s\n\n",
						strings.Replace(fineToolStart, "claude-opus-4-8", tc.model, 1),
						`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
						`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"plain text only"}}`)
					_, _ = fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: %s\n\n",
						`{"type":"content_block_stop","index":0}`,
						`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}`,
						`{"type":"message_stop"}`)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"id":"msg_empty","model":%q,"type":"message","role":"assistant","content":[],"stop_reason":"end_turn","usage":{"input_tokens":20,"output_tokens":0}}`, tc.model)
			}))
			defer upstream.Close()
			body := fmt.Sprintf(`{"model":%q,"max_tokens":512,"stream":%t,"messages":[{"role":"user","content":"read the screen"}],"tools":[{"type":"computer_toolset_20260801","configs":{"left_click":{"enabled":false}}}],"tool_choice":%s}`, tc.model, tc.stream, tc.choice)
			c, w := messages(t, body, true)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			request, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			require.Nil(t, relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, request)))
			assert.EqualValues(t, 2, attempts.Load())
			result := w.Body.String()
			assert.Contains(t, result, `"name":"`+tc.member+`"`)
			assert.Contains(t, result, `"toolset_name":"computer"`)
			assert.Contains(t, result, `"stop_reason":"tool_use"`)
			assert.NotContains(t, result, "plain text only")
			if tc.stream {
				assert.Equal(t, 1, strings.Count(result, "event: message_start"))
				assert.Equal(t, 1, strings.Count(result, "event: message_stop"))
			} else {
				assert.Equal(t, "msg_retry", ojson.Parse(result).Get("id").Str)
			}
		})
	}
}

func TestBedrockStreamComputerChoice(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"capture the screen"}],"tools":[{"type":"computer_toolset_20260801"}],"tool_choice":{"type":"any"}}`, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	typed := check.ClientTools(req)
	require.NotNil(t, typed)
	assert.Len(t, typed.GetTools(), 17)
	assert.Equal(t, map[string]any{"type": "any"}, typed.ToolChoice)
	helper.SetEventStreamHeaders(c)
	for _, event := range []string{
		`{"type":"message_start","message":{"id":"msg_z","type":"message","model":"claude-opus-4-8","role":"assistant","content":[],"usage":{"input_tokens":12,"output_tokens":0}}}`,
		`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":"screenshot","id":"toolu_capture","input":{}}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{"}}`,
		`{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"}"}}`,
		`{"type":"content_block_stop","index":0}`,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":9}}`,
		`{"type":"message_stop"}`,
	} {
		kind := ojson.Parse(event).Get("type").Str
		require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: kind}, event))
	}
	require.NoError(t, check.Emit(func(kind string, data []byte) error {
		return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: kind}, string(data))
	}))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Contains(t, w.Body.String(), `"name":"screenshot"`)
	assert.Contains(t, w.Body.String(), `"toolset_name":"computer"`)
	assert.Contains(t, w.Body.String(), `"id":"toolu_capture"`)
}

func TestLocalBedrockDeferredAddition(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":512,"messages":[{"role":"user","content":"get forecast"},{"role":"system","content":[{"type":"tool_addition","tool":{"type":"tool_reference","name":"get_forecast"}}]}],"tools":[{"name":"get_forecast","defer_loading":true,"input_schema":{"type":"object"}}],"tool_choice":{"type":"tool","name":"get_forecast"}}`, "mid-conversation-tool-changes-2026-07-01")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Contains(t, req.GetStringSystem(), "get_forecast")
	nonce := regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(req.GetStringSystem())
	require.Len(t, nonce, 2)
	replyText(t, c, req.Model, fmt.Sprintf(`{"call":%q,"name":"get_forecast","input":{"city":"Paris"}}`, nonce[1]))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, "get_forecast", ojson.Parse(w.Body.String()).Get("content.0.name").Str)
}

func TestLocalBedrockInvalidStructuredStream(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-sonnet-4-6","max_tokens":2048,"stream":true,"messages":[{"role":"user","content":"hi"}],"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}}`, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	replyText(t, c, req.Model, "[]")
	require.ErrorContains(t, check.Finish(&dto.Usage{}), "schema")
	assert.Empty(t, w.Body.String())
	assert.Empty(t, check.Buffered)
}

func TestLocalBedrockDocumentStream(t *testing.T) {
	c, w, check, req := localMessages(t, fmt.Sprintf(`{"model":"claude-sonnet-4-6","max_tokens":2048,"stream":true,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":%q},"citations":{"enabled":true}}]}]}`, onePageDocument()), "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Contains(t, req.Messages[0].Content, "[[source:1]] Paris")
	replyText(t, c, req.Model, "Paris[[source:1]]")
	require.NotEmpty(t, check.Buffered)
	require.NoError(t, check.Emit(func(event string, data []byte) error {
		return helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: event}, string(data))
	}))
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Contains(t, w.Body.String(), "citations_delta")
	assert.Contains(t, w.Body.String(), `"start_page_number":1`)
	assert.Contains(t, w.Body.String(), `"end_page_number":2`)
	assert.NotContains(t, w.Body.String(), "[[source:")
}

func TestLocalBedrockContextEdits(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-sonnet-4-6","max_tokens":2048,
	"messages":[{"role":"user","content":"query"},{"role":"assistant","content":[{"type":"tool_use","id":"a","name":"lookup","input":{"city":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":"old value"},{"type":"text","text":"continue"}]}],
	"context_management":{"edits":[{"type":"clear_tool_uses_20250919","trigger":{"type":"tool_uses","value":1},"keep":{"type":"tool_uses","value":0},"clear_tool_inputs":true}]}}`, "context-management-2025-06-27")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Empty(t, req.ContextManagement)
	assert.NotContains(t, req.Messages[1].Content, "Paris")
	assert.NotContains(t, req.Messages[2].Content, "old value")
	assert.Contains(t, req.Messages[2].Content, "continue")
	replyText(t, c, req.Model, "result")
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, int64(1), ojson.Parse(w.Body.String()).Get("context_management.applied_edits.0.cleared_tool_uses").Int())
}

func TestLocalBedrockThinkingBinding(t *testing.T) {
	const beta = "thinking-binding-controls-2026-08-01"
	const body = `{"model":"claude-sonnet-4-6","max_tokens":2048,"thinking":{"type":"adaptive","block_binding":{"prefix_mismatch_behavior":%q}},"messages":[{"role":"user","content":%q}%s]}`
	c, w, check, req := localMessages(t, fmt.Sprintf(body, "error", "original", ""), beta)
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	replyText(t, c, req.Model, "hi")
	require.NoError(t, check.Finish(&dto.Usage{}))
	blocks := ojson.Parse(w.Body.String()).Get("content")
	assert.True(t, strings.HasPrefix(blocks.Get("0.signature").Str, "local_v1."))
	history := fmt.Sprintf(`,{"role":"assistant","content":%s},{"role":"user","content":"continue"}`, blocks.Raw)
	for _, tc := range []struct {
		mode, prefix string
		fail, drop   bool
	}{
		{"error", "original", false, false},
		{"error", "edited", true, false},
		{"drop_block", "edited", false, true},
	} {
		c, w, check, req := localMessages(t, fmt.Sprintf(body, tc.mode, tc.prefix, history), beta)
		err := check.Prepare(req, 30, requestplugin.PDFTextPages)
		if tc.fail {
			require.ErrorContains(t, err, "prefix")
			continue
		}
		require.NoError(t, err)
		replyText(t, c, req.Model, "next")
		require.NoError(t, check.Finish(&dto.Usage{}))
		assert.Equal(t, tc.drop, ojson.Parse(w.Body.String()).Get("input_transformations.0").Exists())
	}
}

func TestLocalBedrockPrefixCache(t *testing.T) {
	const body = `{"model":%q,"max_tokens":2048,"messages":[{"role":"user","content":%q}],"cache_control":{"type":"ephemeral"}}`
	long := common.GetUUID() + strings.Repeat("the quick brown fox ", 150)
	for _, tc := range []struct {
		user                int
		model, text, status string
	}{
		{42, "claude-sonnet-4-6", "short", "below-minimum"},
		{42, "claude-sonnet-4-6", long, "write"},
		{42, "claude-sonnet-4-6", long, "hit"},
		{42, "claude-sonnet-4-6", long, "hit"},
		{43, "claude-sonnet-4-6", long, "hit"}, // prefix cache is shared across users
		{42, "claude-opus-4-6", long, "write"},
		{42, "claude-opus-4-6", long, "hit"},
		{42, "claude-haiku-5-5", long, "write"},
	} {
		c, w, check, req := localMessages(t, fmt.Sprintf(body, tc.model, tc.text), "")
		check.Observe(tc.user, 77, time.Now())
		require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
		assert.Equal(t, tc.status, check.LocalCacheStatus())
		replyText(t, c, req.Model, "result")
		require.NoError(t, check.Finish(&dto.Usage{}))
		assert.Equal(t, tc.status, check.Diagnostics()["local_cache_status"])
		wire := ojson.Parse(w.Body.String()).Get("usage")
		// Local estimates are diagnostics only: the client sees the upstream
		// usage and never fabricated cache tokens.
		assert.Equal(t, int64(30), wire.Get("input_tokens").Int())
		assert.Equal(t, int64(0), wire.Get("cache_read_input_tokens").Int())
		assert.Equal(t, int64(0), wire.Get("cache_creation_input_tokens").Int())
		assert.Equal(t, false, check.Diagnostics()["cache_hit"])
	}
	_, _, next, req := localMessages(t, fmt.Sprintf(`{"model":"claude-sonnet-4-6","max_tokens":2048,"messages":[{"role":"user","content":%q},{"role":"assistant","content":"result"},{"role":"user","content":"continue"}],"cache_control":{"type":"ephemeral"}}`, long), "")
	require.NoError(t, next.Prepare(req, 30, requestplugin.PDFTextPages))
	assert.Equal(t, "partial", next.LocalCacheStatus())
}

func TestBedrockMessagesInputTokens(t *testing.T) {
	const body = `{"model":%q,"max_tokens":100,"messages":[{"role":"user","content":%s}]%s}`
	for _, tc := range []struct {
		name, model, content, extra string
		input, want                 int
	}{
		{"short message", "claude-opus-4-8", `"Hi"`, "", 1, 9},
		{"text block", "us.anthropic.claude-sonnet-4-6-v1:0", `[{"type":"text","text":"Hello"}]`, "", 1, 8},
		{"dated model", "claude-haiku-4-5-20251001", `"Yes"`, "", 1, 8},
		{"new family", "claude-fable-5-2", `"Two words"`, "", 2, 11},
		{"already framed", "claude-opus-4-8", `"Hi"`, "", 9, 9},
		{"adaptive", "claude-opus-4-8", `"Seth is twice as old as Brooke. How old is Brooke?"`, `,"thinking":{"type":"adaptive"},"output_config":{"effort":"max"}`, 53, 53},
		{"zero", "claude-opus-5-5", `"Hi"`, "", 0, 0},
		{"requested cache", "claude-mythos-5-2", `"Hi"`, `,"cache_control":{"type":"ephemeral"}`, 1, 1},
		{"system prompt", "claude-sonnet-5-5", `"Hi"`, `,"system":"brief"`, 1, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, w, check, req := localMessages(t, fmt.Sprintf(body, tc.model, tc.content, tc.extra), "")
			require.NoError(t, check.CachePrefixes())
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, req.Model)
			info := relaycommon.GenRelayInfoClaude(c, req)
			info.InitChannelMeta(c)
			raw := fmt.Appendf(nil, `{"id":"msg_a","type":"message","role":"assistant","model":%q,"content":[{"type":"text","text":"Hello"}],"stop_reason":"end_turn","usage":{"input_tokens":%d,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":10,"service_tier":"standard","vendor_id":9007199254740993}}`, tc.model, tc.input)
			state := &claude.ClaudeResponseInfo{}
			require.Nil(t, claude.HandleClaudeResponseData(c, info, state, nil, raw))
			require.NoError(t, check.Finish(state.Usage))
			assert.Equal(t, tc.input, state.Usage.PromptTokens)
			assert.EqualValues(t, tc.input, check.Diagnostics()["input_tokens_with_cache"])
			assert.Empty(t, w.Header().Get("X-New-API-Received-Input-Tokens"))
			if tc.input == tc.want {
				assert.JSONEq(t, string(raw), w.Body.String())
				return
			}
			usage := ojson.Parse(w.Body.String()).Get("usage")
			assert.EqualValues(t, tc.want, usage.Get("input_tokens").Int())
			assert.Empty(t, w.Header().Get("X-New-API-Input-Token-Estimate"))
			assert.Equal(t, "local_messages_estimate", usage.Get("input_tokens_source").Str)
			assert.Equal(t, "10", usage.Get("output_tokens").Raw)
			assert.Equal(t, "standard", usage.Get("service_tier").Str)
			assert.Equal(t, "9007199254740993", usage.Get("vendor_id").Raw)
		})
	}
}

func TestBedrockMessagesStreamInputTokens(t *testing.T) {
	for _, tc := range []struct {
		usage, want string
		received    int
	}{
		{`{"output_tokens":1}`, `{"output_tokens":1}`, 1},
		{`{"input_tokens":1,"output_tokens":1}`, `{"input_tokens":9,"output_tokens":1,"input_tokens_source":"local_messages_estimate"}`, 1},
		{`{"input_tokens":12,"output_tokens":1}`, `{"input_tokens":12,"output_tokens":1}`, 12},
	} {
		_, _, check, req := localMessages(t, `{"model":"claude-sonnet-5-5","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Hello"}]}`, "")
		require.NoError(t, check.Prepare(req, 2, requestplugin.PDFTextPages))
		start, err := check.StreamEvent("message_start", []byte(`{"type":"message_start","message":{"type":"message","role":"assistant","id":"msg_a","model":"claude-sonnet-5-5","content":[],"usage":{"input_tokens":1,"output_tokens":0}}}`))
		require.NoError(t, err)
		assert.Equal(t, "9", ojson.ParseBytes(start).Get("message.usage.input_tokens").Raw)
		delta := fmt.Appendf(nil, `{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":%s}`, tc.usage)
		out, err := check.StreamEvent("message_delta", delta)
		require.NoError(t, err)
		assert.JSONEq(t, tc.want, ojson.ParseBytes(out).Get("usage").Raw)
		_, err = check.StreamEvent("message_stop", []byte(`{"type":"message_stop"}`))
		require.NoError(t, err)
		require.NoError(t, check.Finish(&dto.Usage{}))
		assert.EqualValues(t, tc.received, check.Diagnostics()["input_tokens_with_cache"])
	}
}

func TestBedrockUnrequestedCache(t *testing.T) {
	const body = `{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":"hello"%s}]}]%s}`
	const control = `,"cache_control":{"type":"ephemeral"}`
	for _, tc := range []struct {
		name, block, top       string
		read, write, wantInput int
	}{
		{"first write", "", "", 0, 13471, 13474},
		{"subsequent read and write", "", "", 11120, 1101, 12224},
		{"explicit breakpoint", control, "", 11120, 1101, 3},
		{"automatic breakpoint", "", control, 11120, 1101, 3},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, w, check, req := localMessages(t, fmt.Sprintf(body, tc.block, tc.top), "")
			require.NoError(t, check.CachePrefixes())
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, req.Model)
			info := relaycommon.GenRelayInfoClaude(c, req)
			info.InitChannelMeta(c)
			raw := fmt.Appendf(nil, `{"id":"msg_1","model":"claude-opus-4-8","type":"message","role":"assistant","content":[],"stop_reason":"max_tokens","usage":{"input_tokens":3,"cache_read_input_tokens":%d,"cache_creation_input_tokens":%d,"cache_creation":{"ephemeral_5m_input_tokens":%d,"ephemeral_1h_input_tokens":0},"output_tokens":16,"service_tier":"standard"}}`, tc.read, tc.write, tc.write)
			state := &claude.ClaudeResponseInfo{}
			require.Nil(t, claude.HandleClaudeResponseData(c, info, state, nil, raw))
			require.NoError(t, check.Finish(state.Usage))
			assert.Equal(t, 3, state.Usage.PromptTokens)
			assert.Equal(t, tc.read, state.Usage.PromptTokensDetails.CachedTokens)
			assert.Equal(t, tc.write, state.Usage.PromptTokensDetails.CachedCreationTokens)
			assert.Equal(t, tc.write, state.Usage.ClaudeCacheCreation5mTokens)
			assert.EqualValues(t, tc.read, check.Diagnostics()["cache_read_input_tokens"])
			assert.EqualValues(t, tc.write, check.Diagnostics()["cache_creation_input_tokens"])
			wire := ojson.Parse(w.Body.String()).Get("usage")
			assert.EqualValues(t, tc.wantInput, wire.Get("input_tokens").Int())
			if tc.block != "" || tc.top != "" {
				assert.JSONEq(t, string(raw), w.Body.String())
				return
			}
			assert.Empty(t, check.LocalCacheStatus())
			assert.Empty(t, w.Header().Get("X-New-API-Prompt-Cache"))
			assert.Equal(t, "0", wire.Get("cache_read_input_tokens").Raw)
			assert.Equal(t, "0", wire.Get("cache_creation_input_tokens").Raw)
			assert.Equal(t, "0", wire.Get("cache_creation.ephemeral_5m_input_tokens").Raw)
			assert.Equal(t, "16", wire.Get("output_tokens").Raw)
			assert.Equal(t, "standard", wire.Get("service_tier").Str)
		})
	}
}

func TestBedrockNoImplicitCacheControl(t *testing.T) {
	prompt := strings.Repeat("unchanged prefix ", 1024)
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var sent map[string]any
		assert.NoError(t, common.DecodeJson(req.Body, &sent))
		raw, err := common.Marshal(sent)
		assert.NoError(t, err)
		assert.Equal(t, prompt, ojson.ParseBytes(raw).Get("messages.0.content.0.text").Str)
		assert.NotContains(t, string(raw), `"cache_control"`)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"type":"error","error":{"type":"invalid_request_error","message":"invalid input length"}}`))
	}))
	defer upstream.Close()
	for range 2 {
		c, _ := messages(t, fmt.Sprintf(`{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":[{"type":"text","text":%q}]}]}`, prompt), true)
		common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
		common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
		common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
		request, err := helper.GetAndValidateClaudeRequest(c)
		require.NoError(t, err)
		apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, request))
		require.ErrorContains(t, apiErr, "invalid input length")
	}
}

func TestBedrockUnrequestedCacheStream(t *testing.T) {
	_, _, check, req := localMessages(t, `{"model":"claude-opus-4-8","max_tokens":16,"stream":true,"messages":[{"role":"user","content":"hello"}]}`, "")
	require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
	start, err := check.StreamEvent("message_start", []byte(`{"type":"message_start","message":{"id":"msg_1","model":"claude-opus-4-8","type":"message","role":"assistant","content":[],"usage":{"input_tokens":3,"cache_read_input_tokens":11120,"cache_creation_input_tokens":1101,"cache_creation":{"ephemeral_1h_input_tokens":1101},"output_tokens":0}}}`))
	require.NoError(t, err)
	wire := ojson.ParseBytes(start).Get("message.usage")
	assert.Equal(t, "12224", wire.Get("input_tokens").Raw)
	assert.Equal(t, "0", wire.Get("cache_creation.ephemeral_1h_input_tokens").Raw)
	assert.Equal(t, "0", wire.Get("cache_read_input_tokens").Raw)
	delta, err := check.StreamEvent("message_delta", []byte(`{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"input_tokens":4,"output_tokens":16}}`))
	require.NoError(t, err)
	assert.Equal(t, "12225", ojson.ParseBytes(delta).Get("usage.input_tokens").Raw)
	_, err = check.StreamEvent("message_stop", []byte(`{"type":"message_stop"}`))
	require.NoError(t, err)
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.EqualValues(t, 12225, check.Diagnostics()["input_tokens_with_cache"])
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

	c, w, check, _ = localMessages(t, `{"model":"claude-opus-5-5","max_tokens":128,"messages":[{"role":"user","content":"hello"}],"compaction":{"type":"summarize"}}`, "compact-2026-09-04")
	service.IOCopyBytesGracefully(c, nil, []byte(msg))
	usage = &dto.Usage{}
	require.NoError(t, check.Finish(usage))
	wire := ojson.Parse(w.Body.String()).Get("usage")
	assert.Equal(t, "0", wire.Get("input_tokens").Raw)
	assert.Equal(t, "143", wire.Get("iterations.0.input_tokens").Raw)
	assert.Equal(t, "0", wire.Get("iterations.0.cache_read_input_tokens").Raw)
	assert.Equal(t, 123, usage.PromptTokens)
	assert.Equal(t, 20, usage.PromptTokensDetails.CachedTokens)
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

var testChannel atomic.Int64

func TestBedrockObservations(t *testing.T) {
	channel := int(testChannel.Add(1))
	const body = `{"model":"claude-opus-4-8","max_tokens":128,"messages":[{"role":"user","content":"hello"}],"cache_control":{"type":"ephemeral"}}`
	for i, tc := range []struct {
		user, input, read int
		repeat            bool
	}{
		{42, 100, 0, false}, {42, 10, 90, true}, {43, 100, 0, false},
	} {
		c, _ := messages(t, body, true)
		_, err := helper.GetAndValidateClaudeRequest(c)
		require.NoError(t, err)
		check := bedrock.Begin(c, "claude-opus-4-8", false)
		check.Observe(tc.user, channel, time.Now())
		raw := fmt.Sprintf(`{"type":"message","role":"assistant","model":"claude-opus-4-8","id":"msg_%d","content":[{"type":"thinking","thinking":"x","signature":"opaque"},{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":%d,"cache_read_input_tokens":%d,"output_tokens":3}}`, i, tc.input, tc.read)
		require.NoError(t, check.Check("", []byte(raw)))
		require.NoError(t, check.Finish(&dto.Usage{}))
		report := check.Diagnostics()
		other := model.NewLogOther()
		service.AppendRelayLogAdminInfo(c, nil, other)
		snapshot := other.Snapshot()
		assert.NotContains(t, snapshot, "bedrock_claude")
		assert.Contains(t, snapshot["admin_info"], "bedrock_claude")
		assert.NotContains(t, other.JSONString(), "opaque")
		assert.NotContains(t, other.JSONString(), "hello")
		assert.Equal(t, "automatic", report["cache_mode"])
		assert.Equal(t, int64(100), report["input_tokens_with_cache"])
		assert.Equal(t, tc.read > 0, report["cache_hit"])
		assert.Contains(t, report, "first_text_ms")
		if tc.repeat {
			assert.Equal(t, int64(0), report["input_tokens_delta"])
			assert.Equal(t, true, report["repeated_signature"])
		} else {
			assert.NotContains(t, report, "repeated_signature")
			assert.NotContains(t, report, "baseline_input_tokens")
		}
	}
}

func TestBedrockResponseContracts(t *testing.T) {
	const format = `,"output_config":{"format":{"type":"json_schema","schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}}}`
	const plain = `{"type":"text","text":"hi"}`
	doc := `{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"` + onePageDocument() + `"},"citations":{"enabled":true}}`
	for _, tc := range []struct{ name, prompt, extra, answer, invalid string }{
		{"valid schema", plain, format, `{"type":"text","text":"{\"a\":1}"}`, ""},
		{"invalid schema", plain, format, `{"type":"text","text":"{}"}`, "schema"},
		{"first page", doc, "", `{"type":"text","text":"x","citations":[{"type":"page_location","document_index":0,"start_page_index":1,"end_page_index":2}]}`, ""},
		{"page outside document", doc, "", `{"type":"text","text":"x","citations":[{"type":"page_location","document_index":0,"start_page_index":1,"end_page_index":3}]}`, "citation"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, _ := messages(t, `{"model":"claude-opus-4-8","max_tokens":128,"messages":[{"role":"user","content":[`+tc.prompt+`] }]`+tc.extra+"}", true)
			_, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			check := bedrock.Begin(c, "claude-opus-4-8", false)
			err = check.Check("", []byte(`{"type":"message","role":"assistant","id":"msg","model":"claude-opus-4-8","content":[`+tc.answer+`],"stop_reason":"end_turn","usage":{"input_tokens":12,"output_tokens":2}}`))
			if tc.invalid != "" {
				require.ErrorContains(t, err, tc.invalid)
				return
			}
			require.NoError(t, err)
		})
	}
}

const fineToolBeta = "fine-grained-tool-streaming-2025-05-14"
const fineToolBody = `{"model":"claude-opus-4-8","max_tokens":1024,"stream":true,"messages":[{"role":"user","content":"save my note"}],"tools":[{"name":"save_note","input_schema":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}},{"name":"other","input_schema":{"type":"object"},"eager_input_streaming":false}],"tool_choice":{"type":"tool","name":"save_note","disable_parallel_tool_use":true}}`
const fineToolStart = `{"type":"message_start","message":{"type":"message","id":"msg_a","role":"assistant","model":"claude-opus-4-8","content":[],"usage":{"input_tokens":543,"output_tokens":0}}}`

func messagesRelayFixture(t *testing.T) {
	t.Helper()
	batch, log, timeout := common.BatchUpdateEnabled, common.LogConsumeEnabled, constant.StreamingTimeout
	common.BatchUpdateEnabled, common.LogConsumeEnabled, constant.StreamingTimeout = true, false, 30
	t.Cleanup(func() {
		common.BatchUpdateEnabled, common.LogConsumeEnabled, constant.StreamingTimeout = batch, log, timeout
	})
}

func sendToolAnswer(t *testing.T, w http.ResponseWriter, wire ojson.Result, name string, input gin.H) {
	t.Helper()
	assert.False(t, wire.Get("stream").Bool())
	assert.False(t, wire.Get("tools").Exists())
	assert.False(t, wire.Get("tool_choice").Exists())
	system := wire.Get("system").Str
	assert.Contains(t, system, `"name":"`+name+`"`)
	nonce := regexp.MustCompile(`"call":"([^"]+)"`).FindStringSubmatch(system)
	if !assert.Len(t, nonce, 2) {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	call, err := common.Marshal(gin.H{"call": nonce[1], "name": name, "input": input})
	assert.NoError(t, err)
	w.Header().Set("Content-Type", "application/json")
	_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","id":"msg_retry","model":%q,"content":[{"type":"text","text":%q}],"stop_reason":"end_turn","usage":{"input_tokens":63,"output_tokens":129}}`, wire.Get("model").Str, call)
}

func TestBedrockFineToolRequest(t *testing.T) {
	messagesRelayFixture(t)
	note := strings.Repeat("long text ", 100) + "\n\"end\""
	var attempts atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var sent map[string]any
		assert.NoError(t, common.DecodeJson(req.Body, &sent))
		raw, err := common.Marshal(sent)
		assert.NoError(t, err)
		wire := ojson.ParseBytes(raw)
		attempt := attempts.Add(1)
		if attempt == 3 {
			assert.Empty(t, req.Header.Get("anthropic-beta"))
			assert.NotContains(t, wire.Get("system").Str, `"name":"other"`)
			sendToolAnswer(t, w, wire, "save_note", gin.H{"text": note})
			return
		}
		assert.True(t, wire.Get("stream").Bool())
		assert.Equal(t, "save_note", wire.Get("tools.0.name").Str)
		assert.Equal(t, "string", wire.Get("tools.0.input_schema.properties.text.type").Str)
		assert.JSONEq(t, ojson.Parse(fineToolBody).Get("tool_choice").Raw, wire.Get("tool_choice").Raw)
		if attempt == 1 {
			assert.Equal(t, fineToolBeta, req.Header.Get("anthropic-beta"))
			assert.Equal(t, "true", wire.Get("tools.0.eager_input_streaming").Raw)
			assert.Equal(t, "false", wire.Get("tools.1.eager_input_streaming").Raw)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"invalid_request_error","message":"unsupported eager_input_streaming"}}`)
			return
		}
		assert.Empty(t, req.Header.Get("anthropic-beta"))
		assert.False(t, wire.Get("tools.0.eager_input_streaming").Exists())
		assert.False(t, wire.Get("system").Exists())
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range []string{
			fineToolStart, `{"type":"ping"}`, `{"type":"ping"}`,
			`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":0}}`,
			`{"type":"message_stop"}`,
		} {
			_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ojson.Parse(event).Get("type").Str, event)
		}
	}))
	defer upstream.Close()
	c, w := messages(t, fineToolBody, true)
	c.Request.Header.Set("anthropic-beta", fineToolBeta)
	common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
	common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
	common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
	request, err := helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, request))
	require.Nil(t, apiErr)
	body := w.Body.String()
	assert.Equal(t, 1, strings.Count(body, "event: message_start"))
	assert.Equal(t, 1, strings.Count(body, "event: message_stop"))
	assert.Contains(t, body, `"id":"msg_retry"`)
	assert.NotContains(t, body, "msg_a")
	assert.NotContains(t, body, "event: error")
	assert.Contains(t, body, `"name":"save_note"`)
	assert.Contains(t, body, `"stop_reason":"tool_use"`)
	assert.Greater(t, strings.Count(body, "input_json_delta"), 1)
	assert.Equal(t, note, streamedToolInput(t, body).Get("text").Str)
	assert.EqualValues(t, 3, attempts.Load())
	assert.NotContains(t, request.GetTools()[0], "eager_input_streaming")
}

func streamedToolInput(t *testing.T, body string) ojson.Result {
	t.Helper()
	var args strings.Builder
	for line := range strings.SplitSeq(body, "\n") {
		if data, ok := strings.CutPrefix(line, "data: "); ok {
			args.WriteString(ojson.Parse(data).Get("delta.partial_json").Str)
		}
	}
	require.True(t, ojson.Valid(args.String()))
	return ojson.Parse(args.String())
}

func TestBedrockRequiredToolStreamError(t *testing.T) {
	messagesRelayFixture(t)
	const missing = "upstream did not supply a required tool call"
	const withID = missing + " (request id: 20261217test123)"
	note := strings.Repeat("long text ", 100) + "\n\"end\""
	args, err := common.Marshal(gin.H{"text": note})
	require.NoError(t, err)
	for _, tc := range []struct {
		model, tool, kind, message string
		attempts                   int32
		success, partial           bool
	}{
		{"claude-opus-4-8", "save_note", "new_api_error", withID, 2, true, false},
		{"claude-sonnet-4-6", "archive_entry", "new_api_error", missing, 2, true, false},
		{"claude-haiku-5-5", "write_report", "new_api_error", withID, 2, false, false},
		{"claude-fable-5-2", "publish", "api_error", withID, 1, false, false},
		{"claude-custom", "lookup", "new_api_error", missing + " due to policy", 1, false, false},
		{"claude-mythos-5-2", "draft", "new_api_error", withID, 1, false, true},
	} {
		t.Run(tc.model, func(t *testing.T) {
			body := strings.NewReplacer("claude-opus-4-8", tc.model, "save_note", tc.tool).Replace(fineToolBody)
			start := strings.Replace(fineToolStart, "claude-opus-4-8", tc.model, 1)
			block := fmt.Sprintf(`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","name":%q,"id":"toolu_real","input":{}}}`, tc.tool)
			const delta = `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":%q}}`
			first, last := fmt.Sprintf(delta, args[:500]), fmt.Sprintf(delta, args[500:])
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				raw, err := common.Marshal(sent)
				assert.NoError(t, err)
				wire := ojson.ParseBytes(raw)
				assert.Equal(t, tc.model, wire.Get("model").Str)
				assert.True(t, wire.Get("stream").Bool())
				assert.JSONEq(t, ojson.Parse(body).Get("tool_choice").Raw, wire.Get("tool_choice").Raw)
				assert.Equal(t, tc.tool, wire.Get("tools.0.name").Str)
				assert.JSONEq(t, ojson.Parse(body).Get("tools.0.input_schema").Raw, wire.Get("tools.0.input_schema").Raw)
				w.Header().Set("Content-Type", "text/event-stream")
				attempt := attempts.Add(1)
				if attempt == 1 || !tc.success {
					_, _ = fmt.Fprintf(w, "event: message_start\ndata: %s\n\n", start)
					for range 2 {
						_, _ = fmt.Fprint(w, "event: ping\ndata: {\"type\":\"ping\"}\n\n")
					}
					if tc.partial {
						_, _ = fmt.Fprintf(w, "event: content_block_start\ndata: %s\n\nevent: content_block_delta\ndata: %s\n\n", block, first)
					}
					_, _ = fmt.Fprintf(w, "event: error\ndata: "+`{"type":"error","error":{"type":%q,"message":%q}}`+"\n\n", tc.kind, tc.message)
					return
				}
				assert.Empty(t, req.Header.Get("anthropic-beta"))
				assert.False(t, wire.Get("tools.0.eager_input_streaming").Exists())
				for _, event := range []string{
					strings.Replace(start, "msg_a", "msg_recovered", 1),
					block, first, last,
					`{"type":"content_block_stop","index":0}`,
					`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":22}}`,
					`{"type":"message_stop"}`,
				} {
					_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", ojson.Parse(event).Get("type").Str, event)
				}
			}))
			defer upstream.Close()
			c, w := messages(t, body, true)
			c.Request.Header.Set("anthropic-beta", fineToolBeta)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			assert.Equal(t, tc.attempts, attempts.Load())
			assert.Equal(t, fineToolBeta, c.Request.Header.Get("anthropic-beta"))
			if tc.partial {
				require.Nil(t, apiErr)
				assert.Equal(t, 1, strings.Count(w.Body.String(), "input_json_delta"))
				assert.Equal(t, 1, strings.Count(w.Body.String(), "event: error"))
				assert.NotContains(t, w.Body.String(), "event: message_stop")
				return
			}
			if !tc.success {
				require.ErrorContains(t, apiErr, tc.message)
				if tc.attempts == 2 {
					assert.True(t, types.IsSkipRetryError(apiErr))
				}
				assert.Empty(t, w.Body.String())
				return
			}
			require.Nil(t, apiErr)
			result := w.Body.String()
			assert.NotContains(t, result, "msg_a")
			assert.NotContains(t, result, "event: error")
			assert.Contains(t, result, "toolu_real")
			assert.Contains(t, result, `"name":"`+tc.tool+`"`)
			assert.Equal(t, note, streamedToolInput(t, result).Get("text").Str)
			assert.Equal(t, 1, strings.Count(result, "event: message_start"))
			assert.Equal(t, 2, strings.Count(result, "input_json_delta"))
			assert.Contains(t, result, `"stop_reason":"tool_use"`)
			assert.Equal(t, 1, strings.Count(result, "event: message_stop"))
		})
	}
}

func TestBedrockNativeToolRecovery(t *testing.T) {
	messagesRelayFixture(t)
	for _, tc := range []struct {
		model, reason, content string
		attempts               int32
		wantError              string
	}{
		{"claude-sonnet-4-5", "", "", 2, ""},
		{"claude-fable-5-2", "end_turn", "[]", 2, ""},
		{"claude-mythos-5-2", "end_turn", "[]", 2, "required tool"},
		{"claude-sonnet-5-5", "refusal", "[]", 1, ""},
		{"claude-haiku-5-5", "max_tokens", "[]", 1, ""},
		{"claude-opus-4-7", "tool_use", `[{"type":"tool_use","name":"other","input":{},"id":"toolu_bad"}]`, 1, "tool_choice"},
	} {
		t.Run(tc.model, func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var sent map[string]any
				assert.NoError(t, common.DecodeJson(req.Body, &sent))
				raw, err := common.Marshal(sent)
				assert.NoError(t, err)
				wire := ojson.ParseBytes(raw)
				if attempts.Add(1) == 2 && tc.wantError == "" {
					sendToolAnswer(t, w, wire, "store_entry", gin.H{"text": "value"})
					return
				}
				if tc.reason == "" {
					w.Header().Set("Content-Type", "text/event-stream")
					_, _ = fmt.Fprintf(w, "data: %s\n\ndata: %s\n\ndata: %s\n\n",
						strings.Replace(fineToolStart, "claude-opus-4-8", tc.model, 1),
						`{"type":"ping"}`, `{"type":"message_stop"}`)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"id":"msg_first","model":%q,"type":"message","role":"assistant","content":%s,"stop_reason":%q,"usage":{"input_tokens":15,"output_tokens":1}}`, tc.model, tc.content, tc.reason)
			}))
			defer upstream.Close()
			body := strings.NewReplacer("claude-opus-4-8", tc.model, "save_note", "store_entry").Replace(fineToolBody)
			c, w := messages(t, body, true)
			c.Request.Header.Set("anthropic-beta", fineToolBeta)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, tc.model)
			request, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, request))
			assert.Equal(t, tc.attempts, attempts.Load())
			if tc.wantError != "" {
				require.NotNil(t, apiErr)
				assert.Equal(t, http.StatusBadGateway, apiErr.StatusCode)
				assert.Contains(t, apiErr.Error(), tc.wantError)
				assert.Empty(t, w.Body.String())
				return
			}
			require.Nil(t, apiErr)
			if tc.attempts == 2 {
				assert.Contains(t, w.Body.String(), `"name":"store_entry"`)
				assert.Equal(t, 1, strings.Count(w.Body.String(), "event: message_start"))
				assert.Equal(t, 1, strings.Count(w.Body.String(), "event: message_stop"))
				assert.Contains(t, w.Body.String(), `"stop_reason":"tool_use"`)
				assert.NotContains(t, w.Body.String(), "msg_first")
			} else {
				assert.Contains(t, w.Body.String(), `"stop_reason":"`+tc.reason+`"`)
			}
		})
	}
}

func TestBedrockFineToolStream(t *testing.T) {
	t.Run("wrong tool", func(t *testing.T) {
		c, w, _, _ := localMessages(t, fineToolBody, fineToolBeta)
		require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_start"}, fineToolStart))
		err := helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "content_block_start"}, `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_wrong","name":"other","input":{}}}`)
		require.ErrorContains(t, err, "tool_choice")
		assert.NotContains(t, w.Body.String(), "toolu_wrong")
	})
	for _, choice := range []string{"auto", "any"} {
		t.Run(choice, func(t *testing.T) {
			body := fmt.Sprintf(`{"model":"claude-opus-4-8","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"note","input_schema":{"type":"object"},"eager_input_streaming":true}],"tool_choice":{"type":%q}}`, choice)
			_, _, check, _ := localMessages(t, body, "")
			require.NoError(t, check.Check("message_start", []byte(fineToolStart)))
			err := check.Check("message_delta", []byte(`{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}`))
			if choice == "any" {
				require.ErrorContains(t, err, "required tool")
			} else {
				require.NoError(t, err)
			}
		})
	}
	for _, reason := range []string{"end_turn", "tool_use", "refusal", "max_tokens"} {
		t.Run(reason, func(t *testing.T) {
			c, w, check, _ := localMessages(t, fineToolBody, fineToolBeta)
			require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_start"}, fineToolStart))
			require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "ping"}, `{"type":"ping"}`))
			delta := fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":%q},"usage":{"output_tokens":0}}`, reason)
			err := helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_delta"}, delta)
			if reason == "end_turn" || reason == "tool_use" {
				require.ErrorContains(t, err, "required tool")
				assert.NotContains(t, w.Body.String(), "message_delta")
				return
			}
			require.NoError(t, err)
			require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_stop"}, `{"type":"message_stop"}`))
			require.NoError(t, check.Finish(&dto.Usage{}))
			assert.Contains(t, w.Body.String(), delta)
		})
	}
}

func TestBedrockFineToolDeltas(t *testing.T) {
	for _, mode := range []string{"native", "fallback"} {
		t.Run(mode, func(t *testing.T) {
			c, w, check, req := localMessages(t, fineToolBody, fineToolBeta)
			if mode == "fallback" {
				require.NoError(t, check.Prepare(req, 30, requestplugin.PDFTextPages))
				require.NotNil(t, check.ClientTools(req))
			}
			require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "message_start"}, fineToolStart))
			start := `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_real","name":"save_note","input":{}}}`
			require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "content_block_start"}, start))
			require.Contains(t, w.Body.String(), start)
			for _, part := range []string{`{"text":"`, strings.Repeat("long text ", 100), `\n\"end\""}`} {
				data, err := common.Marshal(gin.H{"type": "content_block_delta", "index": 0, "delta": gin.H{"type": "input_json_delta", "partial_json": part}})
				require.NoError(t, err)
				require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: "content_block_delta"}, string(data)))
				require.Contains(t, w.Body.String(), string(data))
			}
			for _, event := range []string{
				`{"type":"content_block_stop","index":0}`,
				`{"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":312}}`,
				`{"type":"message_stop"}`,
			} {
				require.NoError(t, helper.ClaudeChunkData(c, dto.ClaudeResponse{Type: ojson.Parse(event).Get("type").Str}, event))
			}
			require.NoError(t, check.Finish(&dto.Usage{}))
			assert.Equal(t, 3, strings.Count(w.Body.String(), "input_json_delta"))
			assert.Contains(t, w.Body.String(), `"stop_reason":"tool_use"`)
		})
	}
}

func TestBedrockFineToolChatRequest(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		var sent map[string]any
		assert.NoError(t, common.DecodeJson(req.Body, &sent))
		raw, err := common.Marshal(sent)
		assert.NoError(t, err)
		wire := ojson.ParseBytes(raw)
		name := "screenshot"
		if wire.Get("stream").Bool() {
			name = "save_note"
			assert.Equal(t, "string", wire.Get("tools.0.function.parameters.properties.text.type").Str)
		}
		assert.Equal(t, name, wire.Get("tools.0.function.name").Str)
		assert.Equal(t, "object", wire.Get("tools.0.function.parameters.type").Str)
		assert.JSONEq(t, fmt.Sprintf(`{"type":"function","function":{"name":%q}}`, name), wire.Get("tool_choice").Raw)
		assert.Equal(t, "false", wire.Get("parallel_tool_calls").Raw)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = fmt.Fprint(w, `{"error":{"message":"invalid request"}}`)
	}))
	defer upstream.Close()
	for _, tc := range []struct{ body, beta string }{
		{fineToolBody, fineToolBeta},
		{`{"model":"claude-sonnet-5","max_tokens":512,"messages":[{"role":"user","content":"capture the screen"}],"tools":[{"type":"computer_toolset_20260801"}],"tool_choice":{"type":"tool","name":"screenshot","disable_parallel_tool_use":true}}`, ""},
	} {
		c, _ := messages(t, tc.body, true)
		if tc.beta != "" {
			c.Request.Header.Set("anthropic-beta", tc.beta)
		}
		common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeOpenAI)
		common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
		common.SetContextKey(c, constant.ContextKeyOriginalModel, ojson.Parse(tc.body).Get("model").Str)
		request, err := helper.GetAndValidateClaudeRequest(c)
		require.NoError(t, err)
		apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, request))
		require.NotNil(t, apiErr)
		assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
	}
}

func TestBedrockStrictToolStream(t *testing.T) {
	for _, tc := range []struct{ tail, invalid string }{{"1}", ""}, {"false}", "schema"}} {
		c, _ := messages(t, `{"model":"claude-opus-4-8","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"hi"}],"tools":[{"name":"find","strict":true,"input_schema":{"type":"object","properties":{"x":{"type":"integer"}},"required":["x"]}}]}`, true)
		c.Request.Header.Set("anthropic-beta", "fine-grained-tool-streaming-2025-05-14")
		_, err := helper.GetAndValidateClaudeRequest(c)
		require.NoError(t, err)
		check := bedrock.Begin(c, "claude-opus-4-8", true)
		require.NoError(t, check.Check("message_start", []byte(`{"type":"message_start","message":{"type":"message","id":"msg","role":"assistant","model":"claude-opus-4-8","content":[],"usage":{"input_tokens":1,"output_tokens":0}}}`)))
		require.NoError(t, check.Check("content_block_start", []byte(`{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"tool","name":"find","input":{}}}`)))
		for _, part := range []string{`{"x":`, tc.tail} {
			data, err := common.Marshal(gin.H{"type": "content_block_delta", "index": 0, "delta": gin.H{"type": "input_json_delta", "partial_json": part}})
			require.NoError(t, err)
			require.NoError(t, check.Check("content_block_delta", data))
		}
		err = check.Check("content_block_stop", []byte(`{"type":"content_block_stop","index":0}`))
		if tc.invalid != "" {
			require.ErrorContains(t, err, tc.invalid)
		} else {
			require.NoError(t, err)
		}
	}
}

func TestBedrockKiroDottedModelResponse(t *testing.T) {
	messagesRelayFixture(t)
	const requested = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
	const canonical = "claude-sonnet-4-5-20250929"
	for _, validated := range []bool{true, false} {
		t.Run(fmt.Sprintf("validated=%t", validated), func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				attempts.Add(1)
				var sent map[string]any
				require.NoError(t, common.DecodeJson(req.Body, &sent))
				// Without a configured pool the upstream keeps the requested name.
				assert.Equal(t, requested, fmt.Sprint(sent["model"]))
				w.Header().Set("Content-Type", "application/json")
				// Kiro answers with its dotted model name.
				_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","id":"msg_kiro","model":"claude-sonnet-4.5","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":3,"output_tokens":1}}`)
			}))
			defer upstream.Close()
			c, w := messagesWithCapabilities(t, fmt.Sprintf(`{"model":%q,"max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, requested), validated, allChannelCapabilities())
			// Raw body passthrough would forward the client's model spelling
			// unchanged; this test exercises the converted path.
			common.SetContextKey(c, constant.ContextKeyChannelSetting, dto.ChannelSettings{
				BedrockClaudeValidation: validated,
				Capabilities:            allChannelCapabilities(),
			})
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, requested)
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			require.Nil(t, apiErr)
			require.EqualValues(t, 1, attempts.Load())
			wire := ojson.Parse(w.Body.String())
			assert.Equal(t, canonical, wire.Get("model").Str)
			assert.Equal(t, "ok", wire.Get("content.0.text").Str)
			assert.Empty(t, w.Header().Get("X-New-API-Bedrock-Mode"))
			assert.NotContains(t, w.Header().Get("Access-Control-Expose-Headers"), "X-New-API-")
		})
	}
}

func TestBedrockPDFCapabilityGate(t *testing.T) {
	messagesRelayFixture(t)
	file := pdfWithText("Paris")
	body := fmt.Sprintf(`{"model":"claude-opus-4-8","max_tokens":128,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":%q}},{"type":"text","text":"What city?"}]}]}`, file)
	for _, tc := range []struct {
		name       string
		caps       map[string]bool
		pool       string
		wantNative bool
	}{
		{"default conservative extracts locally", nil, "", false},
		{"native_pdf opt-in relays the document", map[string]bool{bedrock.CapabilityNativePDF: true}, "", true},
		{"kiro pool extracts locally without native_pdf", nil, "kiro", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var attempts atomic.Int32
			var sawDocument, sawExtracted atomic.Bool
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				attempts.Add(1)
				var sent map[string]any
				require.NoError(t, common.DecodeJson(req.Body, &sent))
				raw, err := common.Marshal(sent)
				require.NoError(t, err)
				sawDocument.Store(strings.Contains(string(raw), `"type":"document"`))
				sawExtracted.Store(strings.Contains(string(raw), "Begin attached PDF 1"))
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","id":"msg_pdf","model":"claude-opus-4-8","content":[{"type":"text","text":"Paris"}],"stop_reason":"end_turn","usage":{"input_tokens":20,"output_tokens":2}}`)
			}))
			defer upstream.Close()
			c, w := messagesWithCapabilities(t, body, true, tc.caps)
			if tc.pool != "" {
				common.SetContextKey(c, constant.ContextKeyChannelSetting, dto.ChannelSettings{
					BedrockClaudeValidation: true,
					PassThroughBodyEnabled:  true,
					Pool:                    tc.pool,
				})
			}
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			require.Nil(t, apiErr)
			require.EqualValues(t, 1, attempts.Load())
			assert.Equal(t, tc.wantNative, sawDocument.Load())
			assert.Equal(t, !tc.wantNative, sawExtracted.Load())
			assert.Contains(t, w.Body.String(), "Paris")
		})
	}
}

func TestBedrockServerFailureFallsBackToLocal(t *testing.T) {
	messagesRelayFixture(t)
	var attempts atomic.Int32
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if attempts.Add(1) == 1 {
			w.WriteHeader(http.StatusBadGateway)
			_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"api_error","message":"upstream overloaded"}}`)
			return
		}
		assert.Empty(t, req.Header.Get("Anthropic-Beta"))
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","id":"msg_local","model":"claude-opus-4-8","content":[{"type":"text","text":"fallback ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":2}}`)
	}))
	defer upstream.Close()
	c, w := messages(t, `{"model":"claude-opus-4-8","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`, true)
	common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
	common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
	common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
	req, err := helper.GetAndValidateClaudeRequest(c)
	require.NoError(t, err)
	apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
	require.Nil(t, apiErr)
	assert.EqualValues(t, 2, attempts.Load())
	assert.Contains(t, w.Body.String(), "fallback ok")
}

func TestBedrockSafeguardResultsRequireOutcome(t *testing.T) {
	for _, results := range []string{
		`[{"type":"dangerous_tool_use"}]`,
		`[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{}}}]`,
		`[{"type":"dangerous_tool_use","status":{"tool_uses":{"toolu_x":{"type":"evaluated"}}}}]`,
		`[{"type":"dangerous_tool_use","status":{"tool_uses":{"toolu_x":{"type":"evaluated","outcome":"flagged"}}}}]`,
	} {
		_, _, check, _ := localMessages(t, fmt.Sprintf(safeguardsRequest, "claude-opus-4-8", true), safeguardsBeta)
		require.NoError(t, check.Check("message_start", []byte(`{"type":"message_start","message":{"type":"message","id":"msg_a","role":"assistant","model":"claude-opus-4-8","content":[],"usage":{"input_tokens":7,"output_tokens":0}}}`)))
		delta := fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_details":null,"safeguard_results":%s},"usage":{"output_tokens":1}}`, results)
		err := check.Check("message_delta", []byte(delta))
		require.ErrorContains(t, err, "safeguard")
	}

	valid := `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_w":{"type":"evaluated","outcome":"not_flagged"}}}}]`
	_, _, check, _ := localMessages(t, fmt.Sprintf(safeguardsRequest, "claude-opus-4-8", true), safeguardsBeta)
	require.NoError(t, check.Check("message_start", []byte(`{"type":"message_start","message":{"type":"message","id":"msg_a","role":"assistant","model":"claude-opus-4-8","content":[],"usage":{"input_tokens":7,"output_tokens":0}}}`)))
	require.NoError(t, check.Check("message_delta", []byte(fmt.Sprintf(`{"type":"message_delta","delta":{"stop_reason":"end_turn","stop_details":null,"safeguard_results":%s},"usage":{"output_tokens":1}}`, valid))))
}

func TestBedrockErrorProfileTypes(t *testing.T) {
	for _, tc := range []struct {
		status int
		want   string
	}{
		{400, bedrock.ErrorTypeValidation},
		{401, bedrock.ErrorTypeUnrecognizedClient},
		{403, bedrock.ErrorTypeAccessDenied},
		{408, bedrock.ErrorTypeModelTimeout},
		{409, bedrock.ErrorTypeValidation},
		{413, bedrock.ErrorTypeRequestEntityTooLarge},
		{429, bedrock.ErrorTypeThrottling},
		{500, bedrock.ErrorTypeInternal},
		{502, bedrock.ErrorTypeServiceUnavailable},
		{503, bedrock.ErrorTypeServiceUnavailable},
		{504, bedrock.ErrorTypeModelTimeout},
		{529, bedrock.ErrorTypeOverloaded},
	} {
		w := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(w)
		apiErr := types.NewOpenAIError(fmt.Errorf("upstream failed"), types.ErrorCodeBadResponseStatusCode, tc.status)
		mapped := bedrock.ApplyErrorProfile(c, apiErr)
		require.NotNil(t, mapped)
		assert.Equal(t, tc.status, mapped.StatusCode)
		assert.Equal(t, tc.want, mapped.ToClaudeError().Type)
		assert.Equal(t, tc.want, w.Header().Get("x-amzn-ErrorType"))
		assert.NotEmpty(t, w.Header().Get("x-amzn-requestid"))
		assert.Equal(t, w.Header().Get(common.RequestIdKey), w.Header().Get("x-amzn-requestid"))
	}
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Set(common.RequestIdKey, "fixed-request-id")
	mapped := bedrock.ApplyErrorProfile(c, types.NewOpenAIError(fmt.Errorf("too many"), types.ErrorCodeBadResponseStatusCode, http.StatusTooManyRequests))
	require.NotNil(t, mapped)
	assert.Equal(t, "fixed-request-id", w.Header().Get("x-amzn-requestid"))
	assert.Equal(t, "fixed-request-id", w.Header().Get(common.RequestIdKey))
}

func TestBedrockValidationAndUpstreamErrorProfile(t *testing.T) {
	messagesRelayFixture(t)
	t.Run("validation", func(t *testing.T) {
		c, w := messages(t, `{"model":"deepseek-3.2","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, true)
		_, err := helper.GetAndValidateClaudeRequest(c)
		require.Error(t, err)
		var apiErr *types.NewAPIError
		require.ErrorAs(t, err, &apiErr)
		assert.Equal(t, http.StatusBadRequest, apiErr.StatusCode)
		assert.Equal(t, bedrock.ErrorTypeValidation, apiErr.ToClaudeError().Type)
		assert.Equal(t, bedrock.ErrorTypeValidation, w.Header().Get("x-amzn-ErrorType"))
	})
	t.Run("upstream throttled", func(t *testing.T) {
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusTooManyRequests)
			_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}`)
		}))
		defer upstream.Close()
		c, w := messages(t, `{"model":"claude-opus-4-8","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, true)
		common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
		common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
		common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
		req, err := helper.GetAndValidateClaudeRequest(c)
		require.NoError(t, err)
		apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
		require.NotNil(t, apiErr)
		assert.Equal(t, http.StatusTooManyRequests, apiErr.StatusCode)
		assert.Equal(t, bedrock.ErrorTypeThrottling, apiErr.ToClaudeError().Type)
		assert.Equal(t, bedrock.ErrorTypeThrottling, w.Header().Get("x-amzn-ErrorType"))
		assert.NotEmpty(t, w.Header().Get("x-amzn-requestid"))
	})
}

func TestBedrockServerFallbackCapabilityAndParseFailure(t *testing.T) {
	messagesRelayFixture(t)
	writeBadGateway := func(w http.ResponseWriter) {
		w.WriteHeader(http.StatusBadGateway)
		_, _ = fmt.Fprint(w, `{"type":"error","error":{"type":"api_error","message":"upstream overloaded"}}`)
	}
	writeInvalidJSON := func(w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{"type":"message",`)
	}
	for _, tc := range []struct {
		name         string
		caps         map[string]bool
		first        func(http.ResponseWriter)
		wantAttempts int32
		wantErr      bool
	}{
		{"fallback disabled by default", nil, writeBadGateway, 1, true},
		{"fallback enabled by capability", map[string]bool{bedrock.CapabilityServerFallback: true}, writeBadGateway, 2, false},
		{"parse failure after 200 is not retried", map[string]bool{bedrock.CapabilityServerFallback: true}, writeInvalidJSON, 1, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var attempts atomic.Int32
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if attempts.Add(1) == 1 {
					tc.first(w)
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = fmt.Fprintf(w, `{"type":"message","role":"assistant","id":"msg_local","model":"claude-opus-4-8","content":[{"type":"text","text":"fallback ok"}],"stop_reason":"end_turn","usage":{"input_tokens":5,"output_tokens":2}}`)
			}))
			defer upstream.Close()
			c, w := messagesWithCapabilities(t, `{"model":"claude-opus-4-8","max_tokens":32,"messages":[{"role":"user","content":"hi"}]}`, true, tc.caps)
			common.SetContextKey(c, constant.ContextKeyChannelType, constant.ChannelTypeAnthropic)
			common.SetContextKey(c, constant.ContextKeyChannelBaseUrl, upstream.URL)
			common.SetContextKey(c, constant.ContextKeyOriginalModel, "claude-opus-4-8")
			req, err := helper.GetAndValidateClaudeRequest(c)
			require.NoError(t, err)
			apiErr := relay.ClaudeHelper(c, relaycommon.GenRelayInfoClaude(c, req))
			assert.EqualValues(t, tc.wantAttempts, attempts.Load())
			if tc.wantErr {
				require.NotNil(t, apiErr)
				if tc.name == "parse failure after 200 is not retried" {
					assert.Equal(t, http.StatusInternalServerError, apiErr.StatusCode)
				} else {
					assert.Equal(t, http.StatusBadGateway, apiErr.StatusCode)
					assert.Equal(t, bedrock.ErrorTypeServiceUnavailable, apiErr.ToClaudeError().Type)
				}
				assert.Empty(t, w.Body.String())
				return
			}
			require.Nil(t, apiErr)
			assert.Contains(t, w.Body.String(), "fallback ok")
		})
	}
}

func TestBedrockSafeguardResultsBindToolUse(t *testing.T) {
	const matching = `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_ok":{"type":"evaluated","outcome":"not_flagged"}}}}]`
	const wrongID = `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_other":{"type":"evaluated","outcome":"not_flagged"}}}}]`
	const missingStatusType = `[{"type":"dangerous_tool_use","status":{"tool_uses":{"toolu_ok":{"type":"evaluated","outcome":"not_flagged"}}}}]`
	const missingOutcome = `[{"type":"dangerous_tool_use","status":{"type":"completed","tool_uses":{"toolu_ok":{"type":"evaluated"}}}}]`
	messageWith := func(results string) string {
		if results == "" {
			return `{"type":"message","id":"msg_1","role":"assistant","model":"claude-opus-4-8","content":[{"type":"tool_use","id":"toolu_ok","name":"weather","input":{}}],"stop_reason":"tool_use","usage":{"input_tokens":5,"output_tokens":3}}`
		}
		return fmt.Sprintf(`{"type":"message","id":"msg_1","role":"assistant","model":"claude-opus-4-8","content":[{"type":"tool_use","id":"toolu_ok","name":"weather","input":{}}],"stop_reason":"tool_use","safeguard_results":%s,"usage":{"input_tokens":5,"output_tokens":3}}`, results)
	}
	for _, tc := range []struct {
		name    string
		results string
		wantErr bool
	}{
		{"matching tool_use outcome", matching, false},
		{"outcome for another tool id", wrongID, true},
		{"missing status type", missingStatusType, true},
		{"missing evaluated outcome", missingOutcome, true},
		{"missing safeguard_results", "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, _, check, _ := localMessages(t, fmt.Sprintf(safeguardsRequest, "claude-opus-4-8", false), safeguardsBeta)
			err := check.Check("", []byte(messageWith(tc.results)))
			if tc.wantErr {
				require.ErrorContains(t, err, "safeguard")
			} else {
				require.NoError(t, err)
			}
		})
	}
}

func TestBedrockPublicModelNames(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"claude-opus-4-8-high", "claude-opus-4-8"},
		{"claude-sonnet-4-5-max", "claude-sonnet-4-5-20250929"},
		{"claude-sonnet-4.5", "claude-sonnet-4-5-20250929"},
		{"us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929"},
		{"claude-3-7-sonnet-latest", "claude-3-7-sonnet-20250219"},
		{"claude-mythos-preview", "claude-mythos-preview"},
		{"deepseek-3.2", "deepseek-3.2"},
		{"glm-5", "glm-5"},
		{"", ""},
	} {
		assert.Equal(t, tc.want, bedrock.PublicModelName(tc.in), tc.in)
	}
}

func TestBedrockResponseModelRewriteStripsSuffix(t *testing.T) {
	c, w, check, req := localMessages(t, `{"model":"claude-opus-4-8-high","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}`, "")
	check.SetPublicModel(req.Model)
	replyText(t, c, "claude-opus-4-8", "ok")
	require.NoError(t, check.Finish(&dto.Usage{}))
	assert.Equal(t, "claude-opus-4-8", ojson.Parse(w.Body.String()).Get("model").Str)
}
