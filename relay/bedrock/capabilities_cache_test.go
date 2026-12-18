package bedrock

import (
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/samber/hot"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestRequiredCapabilitiesFromRequest(t *testing.T) {
	const base = `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"messages":[{"role":"user","content":"hello"}]}`
	plain := http.Header{}
	assert.Empty(t, RequiredCapabilities([]byte(base), plain, "claude-sonnet-4-5-20250929"))

	cacheBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"text","text":"hello","cache_control":{"type":"ephemeral"}}]}]}`
	assert.Equal(t, []string{CapabilityPromptCache}, RequiredCapabilities([]byte(cacheBody), plain, "claude-sonnet-4-5-20250929"))

	thinkingBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"thinking":{"type":"enabled","budget_tokens":512},"messages":[{"role":"user","content":"hello"}]}`
	assert.Equal(t, []string{CapabilityThinking}, RequiredCapabilities([]byte(thinkingBody), plain, "claude-sonnet-4-5-20250929"))
	disabledThinking := strings.Replace(thinkingBody, `"enabled"`, `"disabled"`, 1)
	assert.Empty(t, RequiredCapabilities([]byte(disabledThinking), plain, "claude-sonnet-4-5-20250929"))

	contextHeader := http.Header{"Anthropic-Beta": []string{"context-1m-2025-08-07"}}
	assert.Equal(t, []string{CapabilityContext1M}, RequiredCapabilities([]byte(base), contextHeader, "claude-sonnet-4-5-20250929"))
	contextModel := strings.Replace(base, `claude-sonnet-4-5-20250929`, `claude-sonnet-4-5-20250929[1m]`, 1)
	assert.Equal(t, []string{CapabilityContext1M}, RequiredCapabilities([]byte(contextModel), plain, "claude-sonnet-4-5-20250929[1m]"))

	computerBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"tools":[{"type":"computer_20251124","name":"computer"}],"messages":[{"role":"user","content":"hello"}]}`
	assert.Equal(t, []string{CapabilityComputerUse}, RequiredCapabilities([]byte(computerBody), plain, "claude-sonnet-4-5-20250929"))
	computerBeta := http.Header{"Anthropic-Beta": []string{"computer-use-2025-11-24"}}
	assert.Equal(t, []string{CapabilityComputerUse}, RequiredCapabilities([]byte(base), computerBeta, "claude-sonnet-4-5-20250929"))

	safeguardBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"safeguards":[{"type":"dangerous_tool_use"}],"messages":[{"role":"user","content":"hello"}]}`
	assert.Equal(t, []string{CapabilitySafeguards}, RequiredCapabilities([]byte(safeguardBody), plain, "claude-sonnet-4-5-20250929"))

	pdfBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}`
	assert.Equal(t, []string{CapabilityNativePDF}, RequiredCapabilities([]byte(pdfBody), plain, "claude-sonnet-4-5-20250929"))

	fineHeader := http.Header{"Anthropic-Beta": []string{"fine-grained-tool-streaming-2025-05-14"}}
	assert.Equal(t, []string{CapabilityFineGrainedToolStreaming}, RequiredCapabilities([]byte(base), fineHeader, "claude-sonnet-4-5-20250929"))

	// A request needing several capabilities reports all of them.
	combined := http.Header{"Anthropic-Beta": []string{"context-1m-2025-08-07, fine-grained-tool-streaming-2025-05-14"}}
	assert.ElementsMatch(t,
		[]string{CapabilityPromptCache, CapabilityContext1M, CapabilityFineGrainedToolStreaming},
		RequiredCapabilities([]byte(cacheBody), combined, "claude-sonnet-4-5-20250929"))

	// cache_control inside a tool schema property or a tool_use input is data,
	// not a cache checkpoint.
	nestedCacheBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"tools":[{"name":"t","input_schema":{"type":"object","properties":{"cache_control":{"type":"string"}}}}],"messages":[{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"t","input":{"cache_control":"value"}}]}]}`
	assert.Empty(t, RequiredCapabilities([]byte(nestedCacheBody), plain, "claude-sonnet-4-5-20250929"))

	// The same key at legal positions still counts.
	toolCacheBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"tools":[{"name":"t","input_schema":{"type":"object"},"cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hello"}]}`
	assert.Equal(t, []string{CapabilityPromptCache}, RequiredCapabilities([]byte(toolCacheBody), plain, "claude-sonnet-4-5-20250929"))
	systemCacheBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral"}}],"messages":[{"role":"user","content":"hello"}]}`
	assert.Equal(t, []string{CapabilityPromptCache}, RequiredCapabilities([]byte(systemCacheBody), plain, "claude-sonnet-4-5-20250929"))

	// A PDF embedded in a tool_result still requires the native PDF path.
	nestedPDFBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"JVBERi0="}}]}]}]}`
	assert.Equal(t, []string{CapabilityNativePDF}, RequiredCapabilities([]byte(nestedPDFBody), plain, "claude-sonnet-4-5-20250929"))

	// Only genuinely large bodies run the token estimate; this one exceeds
	// 200k tokens through dense math symbols.
	largeBody := `{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,"messages":[{"role":"user","content":"` + strings.Repeat("±", 76000) + `"}]}`
	assert.Equal(t, []string{CapabilityContext1M}, RequiredCapabilities([]byte(largeBody), plain, "claude-sonnet-4-5-20250929"))

	// Local-simulation capabilities never become routing requirements.
	assert.Equal(t, []string{CapabilityPromptCache, CapabilityContext1M, CapabilityComputerUse, CapabilitySafeguards},
		RoutingCapabilities([]string{CapabilityPromptCache, CapabilityThinking, CapabilityNativePDF, CapabilityContext1M,
			CapabilityFineGrainedToolStreaming, CapabilityComputerUse, CapabilitySafeguards}))
}

type fakePrefixStore struct {
	mu   sync.Mutex
	data map[string]int
}

func (f *fakePrefixStore) key(key string, long bool) string {
	return fmt.Sprintf("%t:%s", long, key)
}

func (f *fakePrefixStore) Get(key string, long bool) (int, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	tokens, ok := f.data[f.key(key, long)]
	return tokens, ok
}

func (f *fakePrefixStore) Set(key string, tokens int, long bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.data[f.key(key, long)] = tokens
}

func resetPrefixCaches() {
	shortPrefixes = hot.NewHotCache[string, int](hot.LRU, 16).WithTTL(5 * time.Minute).Build()
	longPrefixes = hot.NewHotCache[string, int](hot.LRU, 16).WithTTL(time.Hour).Build()
}

func cachedResponse(t *testing.T, text string, metadata string) *Response {
	t.Helper()
	body := fmt.Sprintf(`{"model":"claude-sonnet-4-5-20250929","max_tokens":1024,%s"messages":[{"role":"user","content":[{"type":"text","text":%q,"cache_control":{"type":"ephemeral"}}]}]}`,
		metadata, text)
	var request dto.ClaudeRequest
	require.NoError(t, common.Unmarshal([]byte(body), &request))
	rules := &requestRules{request: &request, model: "claude-sonnet-4-5-20250929", breakpoints: 1}
	return &Response{rules: rules, model: rules.model}
}

func TestPrefixCacheSharedAcrossInstances(t *testing.T) {
	store := &fakePrefixStore{data: map[string]int{}}
	previousStore, previousEnabled := prefixCacheRemote, prefixCacheRemoteEnabled
	prefixCacheRemote, prefixCacheRemoteEnabled = store, func() bool { return true }
	t.Cleanup(func() {
		prefixCacheRemote, prefixCacheRemoteEnabled = previousStore, previousEnabled
		resetPrefixCaches()
	})
	resetPrefixCaches()

	text := strings.Repeat("alpha beta gamma delta ", 400)
	first := cachedResponse(t, text, "")
	require.NoError(t, first.CachePrefixes())
	assert.Equal(t, "write", first.LocalCacheStatus())

	// A new process (empty local caches) reuses the shared Redis boundary.
	resetPrefixCaches()
	second := cachedResponse(t, text, `"metadata":{"user_id":"another-user"},`)
	require.NoError(t, second.CachePrefixes())
	assert.Equal(t, "hit", second.LocalCacheStatus())
	assert.Greater(t, second.cache.read, 0)

	resetPrefixCaches()
	third := cachedResponse(t, text+"different", "")
	require.NoError(t, third.CachePrefixes())
	assert.Equal(t, "write", third.LocalCacheStatus())
	assert.Zero(t, third.cache.read)
}

func TestPrefixCacheFallsBackToMemoryWithoutRedis(t *testing.T) {
	prefixCacheRemoteEnabled = func() bool { return false }
	t.Cleanup(func() {
		prefixCacheRemoteEnabled = func() bool { return common.RedisEnabled && common.RDB != nil }
		resetPrefixCaches()
	})
	resetPrefixCaches()

	calls := 0
	previous := prefixCacheRemote
	prefixCacheRemote = prefixStoreFunc(func(string, bool) (int, bool) { calls++; return 0, false })
	t.Cleanup(func() { prefixCacheRemote = previous })

	text := strings.Repeat("alpha beta gamma delta ", 400)
	first := cachedResponse(t, text, "")
	require.NoError(t, first.CachePrefixes())
	second := cachedResponse(t, text, "")
	require.NoError(t, second.CachePrefixes())
	assert.Equal(t, "hit", second.LocalCacheStatus())
	assert.Zero(t, calls)
}

type prefixStoreFunc func(string, bool) (int, bool)

func (f prefixStoreFunc) Get(key string, long bool) (int, bool) { return f(key, long) }
func (prefixStoreFunc) Set(string, int, bool)                   {}

func TestCalibrationAndUsageBaseline(t *testing.T) {
	calibrationMu.Lock()
	calibrationState = map[string]*CalibrationStats{}
	calibrationMu.Unlock()

	assert.Equal(t, 1.0, CalibrationFactor("ccmax", "claude-opus-4-8"))
	RecordCalibration("ccmax", "claude-opus-4-8", 1000, 1500)
	RecordCalibration("ccmax", "claude-opus-4.8", 1000, 1500)
	assert.InDelta(t, 1.5, CalibrationFactor("ccmax", "claude-opus-4-8"), 0.0001)
	assert.Equal(t, 1500, ApplyCalibration("ccmax", "claude-opus-4-8", 1000))
	assert.Equal(t, 1.0, CalibrationFactor("kiro", "claude-opus-4-8"))

	// The factor is clamped and scoped per pool.
	RecordCalibration("kiro", "claude-opus-4-8", 1000, 100000)
	assert.Equal(t, calibrationMaxFactor, CalibrationFactor("kiro", "claude-opus-4-8"))
	snapshot := CalibrationSnapshot()
	assert.Len(t, snapshot, 2)

	baseline := BaselineFor("claude-opus-4-8")
	assert.Equal(t, "claude-opus-4-8", baseline.CanonicalID)
	assert.Equal(t, "claude4.7", baseline.TokenizerFamily)
	assert.Equal(t, 1000000, baseline.ContextWindow)
	assert.Equal(t, 128000, baseline.MaxOutputTokens)
	assert.Equal(t, 0.1, baseline.CacheRead)
	unknown := BaselineFor("custom-model")
	assert.Equal(t, 200000, unknown.ContextWindow)

	anthropic := NormalizeUsage(&dto.Usage{
		PromptTokens: 100, CompletionTokens: 7, UsageSemantic: "anthropic",
		PromptTokensDetails: dto.InputTokenDetails{CachedTokens: 50, CachedCreationTokens: 20},
	})
	assert.Equal(t, 100, anthropic.InputTokens)
	assert.Equal(t, 50, anthropic.CacheReadInputTokens)
	assert.Equal(t, 20, anthropic.CacheCreationInputTokens)
	assert.Equal(t, 170, anthropic.TotalInputTokens)
	assert.Equal(t, 177, anthropic.TotalTokens)

	openai := NormalizeUsage(&dto.Usage{
		PromptTokens: 100, CompletionTokens: 7, UsageSemantic: "openai",
		PromptTokensDetails: dto.InputTokenDetails{CachedTokens: 50},
	})
	assert.Equal(t, 100, openai.TotalInputTokens)
	assert.Equal(t, 107, openai.TotalTokens)

	// Calibration is applied to local estimates only.
	calibrationMu.Lock()
	calibrationState = map[string]*CalibrationStats{}
	calibrationMu.Unlock()
	RecordCalibration("ccmax", "claude-sonnet-4-5-20250929", 1000, 2000)
	r := cachedResponse(t, strings.Repeat("alpha beta gamma delta ", 400), "")
	r.SetPool("ccmax")
	require.NoError(t, r.CachePrefixes())
	if r.cache.rawEstimate <= 0 {
		t.Fatal("expected a raw estimate")
	}
	assert.Equal(t, 2*r.cache.rawEstimate, r.cache.estimate)
	assert.Equal(t, 1.0, CalibrationFactor("", "claude-sonnet-4-5-20250929"))

	// Client-facing usage keeps the provider's actual counters: calibration
	// only scales local estimates and never rewrites reported token counts.
	usageEvent := []byte(`{"type":"message_start","message":{"usage":{"input_tokens":100,"cache_read_input_tokens":50,"cache_creation_input_tokens":20,"output_tokens":1}}}`)
	out := r.ClientUsage("message_start", usageEvent)
	assert.JSONEq(t, string(usageEvent), string(out))
}

type fakeCalibrationBackend struct {
	mu   sync.Mutex
	data map[string]CalibrationStats
}

func (f *fakeCalibrationBackend) Add(pool, model string, estimate, actual int64) CalibrationStats {
	f.mu.Lock()
	defer f.mu.Unlock()
	key := pool + "/" + model
	stats := f.data[key]
	stats.Pool, stats.Model = pool, model
	stats.EstimateSum += estimate
	stats.ActualSum += actual
	stats.Samples++
	stats.Factor = calibrationFactorOf(&stats)
	f.data[key] = stats
	return stats
}

func (f *fakeCalibrationBackend) Get(pool, model string) (CalibrationStats, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	stats, ok := f.data[pool+"/"+model]
	return stats, ok
}

func (f *fakeCalibrationBackend) List() []CalibrationStats {
	f.mu.Lock()
	defer f.mu.Unlock()
	entries := make([]CalibrationStats, 0, len(f.data))
	for _, stats := range f.data {
		entries = append(entries, stats)
	}
	return entries
}

func TestCalibrationSharedAcrossInstances(t *testing.T) {
	previousBackend, previousEnabled := calibrationShared, calibrationSharedEnabled
	fake := &fakeCalibrationBackend{data: map[string]CalibrationStats{}}
	calibrationShared, calibrationSharedEnabled = fake, func() bool { return true }
	t.Cleanup(func() {
		calibrationShared, calibrationSharedEnabled = previousBackend, previousEnabled
		calibrationMu.Lock()
		calibrationState = map[string]*CalibrationStats{}
		calibrationMu.Unlock()
	})
	calibrationMu.Lock()
	calibrationState = map[string]*CalibrationStats{}
	calibrationMu.Unlock()

	RecordCalibration("ccmax", "claude-opus-4-8", 1000, 1500)
	// Simulate another instance with no local samples: it still reads the
	// shared aggregate.
	calibrationMu.Lock()
	calibrationState = map[string]*CalibrationStats{}
	calibrationMu.Unlock()
	assert.InDelta(t, 1.5, CalibrationFactor("ccmax", "claude-opus-4-8"), 0.0001)
	assert.Equal(t, 1500, ApplyCalibration("ccmax", "claude-opus-4-8", 1000))
	snapshot := CalibrationSnapshot()
	require.Len(t, snapshot, 1)
	assert.Equal(t, int64(1), snapshot[0].Samples)
	assert.InDelta(t, 1.5, snapshot[0].Factor, 0.0001)
}

func TestDiagnosticsIncludesBaselineAndNormalizedUsage(t *testing.T) {
	r := cachedResponse(t, strings.Repeat("alpha beta gamma delta ", 400), "")
	r.Observe(1, 2, time.Now())
	r.pool = "ccmax"
	r.input, r.read, r.written, r.output = 100, 50, 20, 7
	r.record()
	diag := r.Diagnostics()
	require.Contains(t, diag, "token_baseline")
	require.Contains(t, diag, "normalized_usage")
	normalized, ok := diag["normalized_usage"].(NormalizedUsage)
	require.True(t, ok)
	assert.Equal(t, 170, normalized.TotalInputTokens)
	assert.Equal(t, 177, normalized.TotalTokens)
	baseline, ok := diag["token_baseline"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "claude", baseline["tokenizer_family"])
	assert.Equal(t, 200000, baseline["context_window"])
}
