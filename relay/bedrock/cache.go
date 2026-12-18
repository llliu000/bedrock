package bedrock

import (
	"crypto/sha256"
	"fmt"
	"hash"
	"strings"
	"time"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/tokenkit"
	"github.com/samber/hot"
)

// Cache only prefix tokenization results, never prompts or generated answers.
// These estimates are separate from the provider's usage and billing counters.
var shortPrefixes = hot.NewHotCache[string, int](hot.LRU, 4096).WithTTL(5 * time.Minute).Build()
var longPrefixes = hot.NewHotCache[string, int](hot.LRU, 4096).WithTTL(time.Hour).Build()

type prefixCache struct {
	digest               hash.Hash
	model                string
	total, read, written int
	estimate             int
	rawEstimate          int
	shortTextTokens      int
	nonText              bool
	pending              strings.Builder
	recent               [20]struct {
		digest [sha256.Size]byte
		end    int
	}
	count int
}

// CachePrefixes counts a logical request once even on native fallback.
func (r *Response) CachePrefixes() error {
	if r.rules == nil || r.cache != nil {
		return nil
	}
	req := r.rules.request
	p := &prefixCache{}
	p.model = r.rules.model
	p.digest = sha256.New()
	// The prefix cache is keyed by the model fingerprint and the request
	// prefix only: never the user ID, channel ID or metadata.user_id. Requests
	// with identical prefixes share a cache boundary no matter who sends them.
	p.digest.Write([]byte(p.model))
	for _, t := range req.GetTools() {
		if err := p.block("tool", t, ""); err != nil {
			return err
		}
	}
	if req.System != nil {
		if err := p.content("system", req.System, ""); err != nil {
			return err
		}
	}
	for i, msg := range req.Messages {
		ttl := ""
		if r.rules.automaticCache && i == len(req.Messages)-1 {
			ttl = r.rules.lastTTL
		}
		if err := p.content(msg.Role, msg.Content, ttl); err != nil {
			return err
		}
	}
	rawEstimate := p.total + tokenkit.Estimate(p.model, p.pending.String())
	// Some compatible endpoints count just the text. Only consider a
	// fallback when a single plain turn is shorter than its role framing.
	// Estimate the complete turn with the requested model's tokenizer family.
	if r.rules.breakpoints == 0 && req.System == nil && req.Tools == nil && !p.nonText &&
		len(req.Messages) == 1 && req.Messages[0].Role == "user" && rawEstimate > 0 {
		const prefix, suffix = "user\n", "\nassistant\n"
		if rawEstimate < tokenkit.Estimate(p.model, prefix+suffix) {
			p.shortTextTokens = rawEstimate
			rawEstimate = tokenkit.Estimate(p.model, prefix+p.pending.String()+suffix)
		}
	}
	p.rawEstimate = rawEstimate
	// Per-pool calibration applies to local estimates only. The provider's
	// reported usage remains the source for client usage and billing.
	p.estimate = ApplyCalibration(r.pool, p.model, rawEstimate)
	p.pending.Reset()
	p.digest = nil
	r.cache = p
	return nil
}

func (p *prefixCache) content(role string, value any, autoTTL string) error {
	blocks, ok := value.([]any)
	if !ok {
		return p.block(role, value, autoTTL)
	}
	for i, block := range blocks {
		ttl := ""
		if i == len(blocks)-1 {
			ttl = autoTTL
		}
		if err := p.block(role, block, ttl); err != nil {
			return err
		}
	}
	return nil
}

func (p *prefixCache) block(role string, block any, ttl string) error {
	raw, err := common.Marshal(block)
	if err != nil {
		return err
	}
	fmt.Fprintf(p.digest, "/%s/%d/", role, len(raw))
	p.digest.Write(raw)
	b := ojson.ParseBytes(raw)
	control := b.Get("cache_control")
	if b.Get("type").Str == "tool_addition" && !control.Exists() {
		control = b.Get("tool.definition.cache_control")
	}
	if control.Exists() {
		ttl = "5m"
		if control.Get("ttl").Str == "1h" {
			ttl = "1h"
		}
	}
	switch {
	case b.Type == ojson.String:
		p.pending.WriteString(b.Str)
	case b.Get("type").Str == "text":
		p.pending.WriteString(b.Get("text").Str)
	case b.Get("type").Str == "image" || b.Get("source.type").Str == "base64":
		// Do not count encoded media bytes as text.
		p.nonText = true
	default:
		p.nonText = true
		p.pending.Write(raw)
	}
	// Automatic checkpoints move as the conversation grows. Probe the
	// most recent boundaries, reusing the longest matching prefix.
	slot := &p.recent[p.count%len(p.recent)]
	p.digest.Sum(slot.digest[:0])
	slot.end = p.pending.Len()
	p.count++
	if ttl == "" {
		return nil
	}
	long := ttl == "1h"
	start := 0
	for i := range min(p.count, len(p.recent)) {
		entry := &p.recent[(p.count-1-i)%len(p.recent)]
		key := string(entry.digest[:])
		if tokens, hit := prefixCacheGet(key, long); hit {
			p.total, p.read, start = tokens, tokens, entry.end
			prefixCacheSet(key, tokens, long)
			break
		}
	}
	p.total += tokenkit.Estimate(p.model, p.pending.String()[start:])
	p.pending.Reset()
	p.count = 0
	const minimumPrefixTokens = 512
	if p.total >= minimumPrefixTokens {
		p.written = p.total - p.read
		prefixCacheSet(string(slot.digest[:]), p.total, long)
	}
	return nil
}

func (r *Response) LocalCacheStatus() string {
	if r.cache == nil || r.rules.breakpoints == 0 {
		return ""
	}
	p := r.cache
	switch {
	case p.read > 0 && p.written > 0:
		return "partial"
	case p.read > 0:
		return "hit"
	case p.written > 0:
		return "write"
	default:
		return "below-minimum"
	}
}

// Claude reports cache writes both as an aggregate and by TTL. The two
// representations describe the same tokens.
func cacheWrites(usage ojson.Result) int64 {
	if n := usage.Get("cache_creation_input_tokens").Int(); n > 0 {
		return n
	}
	return usage.Get("cache_creation.ephemeral_5m_input_tokens").Int() + usage.Get("cache_creation.ephemeral_1h_input_tokens").Int()
}

func mergeCachedInput(fields object, total int64) {
	fields["input_tokens"] = total
	fields["cache_read_input_tokens"] = 0
	fields["cache_creation_input_tokens"] = 0
	if ttl, ok := fields["cache_creation"].(object); ok {
		ttl["ephemeral_5m_input_tokens"] = 0
		ttl["ephemeral_1h_input_tokens"] = 0
	}
	delete(fields, "cache_source")
}

// ClientUsage only adapts the validated wire response. The adaptor and
// diagnostics keep the provider's actual cache breakdown for settlement.
func (r *Response) ClientUsage(event string, data []byte) []byte {
	// The client always sees the public canonical model ID, never the upstream
	// spelling (Kiro's dotted names, Bedrock prefixes, channel mappings).
	if r.publicModel != "" {
		if event == "" {
			data = RewriteResponseModel(data, r.publicModel)
		} else if event == "message_start" {
			data = RewriteMessageStartModel(event, data, r.publicModel)
		}
	}
	if r.rules == nil || (event != "" && event != "message_start" && event != "message_delta") {
		return data
	}
	p := r.cache
	noCache := r.rules.breakpoints == 0
	if !noCache && (p == nil || p.read+p.written == 0 || r.read+r.written != 0 || r.iterations != nil) {
		return data
	}
	path := "usage"
	if event == "message_start" {
		path = "message.usage"
	}
	usage := ojson.GetBytesNoCopy(data, path)
	if noCache && r.read+r.written == 0 && !usage.Get("iterations").Exists() {
		// Never infer an input count on an output-only delta. Patch just
		// these fields so the original counters stay available for billing.
		input := usage.Get("input_tokens").Int()
		if p == nil || input <= 0 || input > int64(p.shortTextTokens) || r.iterations != nil || usage.Get("input_tokens_source").Exists() {
			return data
		}
		out, err := ojson.SetBytes(data, path+".input_tokens", p.estimate)
		if err != nil {
			return data
		}
		out, err = ojson.SetBytes(out, path+".input_tokens_source", "local_messages_estimate")
		if err != nil {
			return data
		}
		return out
	}
	var fields object
	if noCache {
		// Deltas are cumulative and may omit counters already received
		// at message_start. Leave an output-only delta untouched.
		iterations := usage.Get("iterations").Array()
		if common.UnmarshalJsonStr(usage.Raw, &fields) != nil {
			return data
		}
		merge := r.read+r.written > 0 && (fields["input_tokens"] != nil || fields["cache_read_input_tokens"] != nil ||
			fields["cache_creation_input_tokens"] != nil || fields["cache_creation"] != nil)
		if merge {
			mergeCachedInput(fields, r.input+r.read+r.written)
		}
		// Iterations have independent counts. Never add them again to
		// the top-level usage or change the adaptor's compaction totals.
		parts, _ := fields["iterations"].([]any)
		if len(parts) != len(iterations) {
			return data
		}
		for i, part := range iterations {
			cached := part.Get("cache_read_input_tokens").Int() + cacheWrites(part)
			if item, ok := parts[i].(object); ok && cached > 0 {
				mergeCachedInput(item, part.Get("input_tokens").Int()+cached)
				merge = true
			}
		}
		if !merge {
			return data
		}
	} else {
		// A cache-aware request whose upstream returned no cache counters gets
		// no locally estimated cache numbers: never fabricate cache hits that
		// the provider did not report.
		return data
	}
	encoded, err := common.Marshal(fields)
	if err != nil || usage.Index <= 0 || usage.Index+len(usage.Raw) > len(data) {
		return data
	}
	out := make([]byte, 0, len(data)-len(usage.Raw)+len(encoded))
	out = append(out, data[:usage.Index]...)
	out = append(out, encoded...)
	return append(out, data[usage.Index+len(usage.Raw):]...)
}
