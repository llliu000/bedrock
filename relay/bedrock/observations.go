package bedrock

import (
	"crypto/sha256"
	"fmt"
	"sync"
	"time"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/samber/hot"
)

// Bound both retention and cardinality. These are per-process observations,
// never proof of model identity or a substitute for provider usage.
var history = hot.NewHotCache[string, int64](hot.LRU, 8192).WithTTL(time.Hour).Build()
var historyMu sync.Mutex

type observations struct {
	scope                 string
	start                 time.Time
	firstEvent, firstText time.Time
	input, read, written  int64
	output                int64
	fragments             int
	report                map[string]any
}

func (r *Response) Observe(user, channel int, start time.Time) {
	if start.IsZero() {
		start = time.Now()
	}
	r.start = start
	r.scope = fmt.Sprintf("%d/%d/%x", user, channel, sha256.Sum256([]byte(r.model)))
}

func (r *Response) observeEvent(event string, obj ojson.Result) {
	if r.firstEvent.IsZero() && event != "ping" {
		r.firstEvent = time.Now()
	}
	if !r.firstText.IsZero() {
		return
	}
	switch event {
	case "":
		for _, block := range obj.Get("content").Array() {
			if block.Get("type").Str == "text" && block.Get("text").Str != "" {
				r.firstText = time.Now()
				return
			}
		}
	case "content_block_start":
		if obj.Get("content_block.text").Str != "" {
			r.firstText = time.Now()
		}
	case "content_block_delta":
		if obj.Get("delta.text").Str != "" {
			r.firstText = time.Now()
		}
	}
}

func (r *Response) record() {
	if r.scope == "" || r.report != nil || r.rules == nil {
		return
	}
	total := r.input + r.read + r.written
	mode := "none"
	if r.rules.automaticCache {
		mode = "automatic"
	} else if r.rules.breakpoints > 0 {
		mode = "explicit"
	}
	report := map[string]any{
		"input_tokens_with_cache":     total,
		"cache_mode":                  mode,
		"cache_read_input_tokens":     r.read,
		"cache_creation_input_tokens": r.written,
		"cache_hit":                   r.read > 0,
		"duration_ms":                 time.Since(r.start).Milliseconds(),
		"tool_input_fragments":        r.fragments,
	}
	baseline := BaselineFor(r.model)
	report["token_baseline"] = map[string]any{
		"tokenizer_family":          baseline.TokenizerFamily,
		"context_window":            baseline.ContextWindow,
		"max_output_tokens":         baseline.MaxOutputTokens,
		"cache_read_multiplier":     baseline.CacheRead,
		"cache_write_5m_multiplier": baseline.CacheWrite5m,
		"cache_write_1h_multiplier": baseline.CacheWrite1h,
	}
	report["normalized_usage"] = NormalizeUsage(&dto.Usage{
		PromptTokens:     int(r.input),
		CompletionTokens: int(r.output),
		UsageSemantic:    "anthropic",
		PromptTokensDetails: dto.InputTokenDetails{
			CachedTokens:         int(r.read),
			CachedCreationTokens: int(r.written),
		},
	})
	if r.cache != nil {
		report["original_input_token_estimate"] = r.cache.estimate
		if r.pool != "" && r.cache.rawEstimate > 0 && total > 0 {
			RecordCalibration(r.pool, r.model, int64(r.cache.rawEstimate), total)
			report["estimate_calibration_factor"] = CalibrationFactor(r.pool, r.model)
		}
	}
	if status := r.LocalCacheStatus(); status != "" {
		report["local_cache_status"] = status
		report["local_cache_read_input_tokens"] = r.cache.read
		report["local_cache_creation_input_tokens"] = r.cache.written
	}
	if !r.firstEvent.IsZero() {
		report["first_event_ms"] = r.firstEvent.Sub(r.start).Milliseconds()
	}
	if !r.firstText.IsZero() {
		report["first_text_ms"] = r.firstText.Sub(r.start).Milliseconds()
	}
	// A first observation is not a zero baseline. Compare only identical
	// requests and keep the initial sample until it expires.
	historyMu.Lock()
	defer historyMu.Unlock()
	key := fmt.Sprintf("%s/input/%x", r.scope, r.rules.digest)
	if baseline, ok, _ := history.Get(key); ok {
		report["baseline_input_tokens"] = baseline
		report["input_tokens_delta"] = total - baseline
	} else if total > 0 {
		history.Set(key, total)
	}
	for signature := range r.signatures {
		key := fmt.Sprintf("%s/signature/%x", r.scope, sha256.Sum256([]byte(signature)))
		if _, ok, _ := history.Get(key); ok {
			report["repeated_signature"] = true
		}
		history.Set(key, 1)
	}
	r.report = report
}

func (r *Response) Diagnostics() map[string]any { return r.report }
