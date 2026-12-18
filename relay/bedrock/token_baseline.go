package bedrock

import (
	"math"
	"sort"
	"strings"
	"sync"

	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/setting/modelfingerprint"
	"github.com/QuantumNous/new-api/tokenkit"
)

// TokenBaseline is the token accounting reference for a canonical model.
// Cache multipliers are relative to the normal input token price.
type TokenBaseline struct {
	CanonicalID     string
	TokenizerFamily string
	ContextWindow   int
	MaxOutputTokens int
	CacheRead       float64
	CacheWrite5m    float64
	CacheWrite1h    float64
}

// BaselineFor returns the token baseline of a model name through the
// embedded fingerprint registry.
func BaselineFor(raw string) TokenBaseline {
	canonical := strings.TrimSpace(raw)
	if resolved, ok := modelfingerprint.Canonical(raw); ok {
		canonical = resolved
	}
	baseline := TokenBaseline{
		CanonicalID:     canonical,
		TokenizerFamily: string(tokenkit.ModelFamily(canonical)),
		ContextWindow:   200000,
		MaxOutputTokens: 8192,
		CacheRead:       0.1,
		CacheWrite5m:    1.25,
		CacheWrite1h:    2.0,
	}
	if model, ok := modelfingerprint.Resolve(canonical); ok {
		if model.ContextWindow > 0 {
			baseline.ContextWindow = model.ContextWindow
		}
		if model.MaxOutputTokens > 0 {
			baseline.MaxOutputTokens = model.MaxOutputTokens
		}
	}
	return baseline
}

// NormalizedUsage is the unified view of provider usage. InputTokens is the
// uncached input; TotalInputTokens follows the provider's own semantic
// (Anthropic reports cache tokens separately, OpenAI-compatible pools include
// cached tokens in the prompt count).
type NormalizedUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	TotalInputTokens         int `json:"total_input_tokens"`
	TotalTokens              int `json:"total_tokens"`
}

// NormalizeUsage maps provider usage to the unified fields without altering
// the source values.
func NormalizeUsage(usage *dto.Usage) NormalizedUsage {
	if usage == nil {
		return NormalizedUsage{}
	}
	input := usage.PromptTokens
	if input == 0 {
		input = usage.InputTokens
	}
	output := usage.CompletionTokens
	if output == 0 {
		output = usage.OutputTokens
	}
	cacheRead := usage.PromptTokensDetails.CachedTokens
	if cacheRead == 0 && usage.InputTokensDetails != nil {
		cacheRead = usage.InputTokensDetails.CachedTokens
	}
	cacheWrite := usage.PromptTokensDetails.CachedCreationTokens
	if cacheWrite == 0 {
		cacheWrite = usage.ClaudeCacheCreation5mTokens + usage.ClaudeCacheCreation1hTokens
	}
	if cacheWrite == 0 && usage.InputTokensDetails != nil {
		cacheWrite = usage.InputTokensDetails.CacheCreationInputTokens
	}
	totalInput := input
	if strings.EqualFold(usage.UsageSemantic, "anthropic") {
		totalInput = input + cacheRead + cacheWrite
	}
	return NormalizedUsage{
		InputTokens:              input,
		OutputTokens:             output,
		CacheReadInputTokens:     cacheRead,
		CacheCreationInputTokens: cacheWrite,
		TotalInputTokens:         totalInput,
		TotalTokens:              totalInput + output,
	}
}

// CalibrationStats is the running estimate-versus-actual comparison for one
// pool and canonical model. Factor is actual/estimate, clamped to a sane range.
type CalibrationStats struct {
	Pool        string  `json:"pool"`
	Model       string  `json:"model"`
	EstimateSum int64   `json:"estimate_sum"`
	ActualSum   int64   `json:"actual_sum"`
	Samples     int64   `json:"samples"`
	Factor      float64 `json:"factor"`
}

var (
	calibrationMu    sync.Mutex
	calibrationState = map[string]*CalibrationStats{}
)

const (
	calibrationMinFactor = 0.25
	calibrationMaxFactor = 4.0
)

func calibrationKey(pool, model string) (string, string) {
	pool = strings.ToLower(strings.TrimSpace(pool))
	canonical := strings.TrimSpace(model)
	if resolved, ok := modelfingerprint.Canonical(model); ok {
		canonical = resolved
	}
	return pool, canonical
}

func calibrationFactorOf(stats *CalibrationStats) float64 {
	if stats == nil || stats.EstimateSum <= 0 || stats.Samples <= 0 {
		return 1
	}
	factor := float64(stats.ActualSum) / float64(stats.EstimateSum)
	if factor < calibrationMinFactor {
		return calibrationMinFactor
	}
	if factor > calibrationMaxFactor {
		return calibrationMaxFactor
	}
	return factor
}

// RecordCalibration adds one estimate/actual sample for a pool and model.
func RecordCalibration(pool, model string, estimate, actual int64) {
	if estimate <= 0 || actual <= 0 {
		return
	}
	pool, canonical := calibrationKey(pool, model)
	if pool == "" || canonical == "" {
		return
	}
	key := pool + "/" + canonical
	calibrationMu.Lock()
	stats := calibrationState[key]
	if stats == nil {
		stats = &CalibrationStats{Pool: pool, Model: canonical}
		calibrationState[key] = stats
	}
	stats.EstimateSum += estimate
	stats.ActualSum += actual
	stats.Samples++
	stats.Factor = calibrationFactorOf(stats)
	calibrationMu.Unlock()
	if calibrationSharedEnabled() {
		calibrationShared.Add(pool, canonical, estimate, actual)
	}
}

// CalibrationFactor returns the actual/estimate factor for a pool and model,
// or 1 when there are no samples.
func CalibrationFactor(pool, model string) float64 {
	pool, canonical := calibrationKey(pool, model)
	if pool == "" || canonical == "" {
		return 1
	}
	if calibrationSharedEnabled() {
		if stats, ok := calibrationShared.Get(pool, canonical); ok {
			return stats.Factor
		}
	}
	calibrationMu.Lock()
	defer calibrationMu.Unlock()
	return calibrationFactorOf(calibrationState[pool+"/"+canonical])
}

// ApplyCalibration scales a local token estimate by the pool/model factor.
func ApplyCalibration(pool, model string, estimate int) int {
	if estimate <= 0 {
		return estimate
	}
	factor := CalibrationFactor(pool, model)
	return int(math.Round(float64(estimate) * factor))
}

// CalibrationSnapshot returns the calibration table. When the shared store
// is enabled its aggregate values replace the local entries and add entries
// recorded by other instances.
func CalibrationSnapshot() []CalibrationStats {
	calibrationMu.Lock()
	byKey := make(map[string]CalibrationStats, len(calibrationState))
	for key, stats := range calibrationState {
		copyStats := *stats
		copyStats.Factor = calibrationFactorOf(stats)
		byKey[key] = copyStats
	}
	calibrationMu.Unlock()
	if calibrationSharedEnabled() {
		for _, stats := range calibrationShared.List() {
			byKey[stats.Pool+"/"+stats.Model] = stats
		}
	}
	snapshot := make([]CalibrationStats, 0, len(byKey))
	for _, stats := range byKey {
		snapshot = append(snapshot, stats)
	}
	sort.Slice(snapshot, func(i, j int) bool {
		if snapshot[i].Pool != snapshot[j].Pool {
			return snapshot[i].Pool < snapshot[j].Pool
		}
		return snapshot[i].Model < snapshot[j].Model
	})
	return snapshot
}
