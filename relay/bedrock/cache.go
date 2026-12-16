package bedrock

import (
	"crypto/sha256"
	"fmt"
	"hash"
	"net/http"
	"strconv"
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
	fmt.Fprintf(p.digest, "%s/%s", r.scope, p.model)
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
	p.estimate = p.total + tokenkit.Estimate(p.model, p.pending.String())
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
	default:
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
	cache := shortPrefixes
	if ttl == "1h" {
		cache = longPrefixes
	}
	start := 0
	for i := range min(p.count, len(p.recent)) {
		entry := &p.recent[(p.count-1-i)%len(p.recent)]
		key := string(entry.digest[:])
		if tokens, hit, _ := cache.Get(key); hit {
			p.total, p.read, start = tokens, tokens, entry.end
			cache.Set(key, tokens)
			break
		}
	}
	p.total += tokenkit.Estimate(p.model, p.pending.String()[start:])
	p.pending.Reset()
	p.count = 0
	const minimumPrefixTokens = 512
	if p.total >= minimumPrefixTokens {
		p.written = p.total - p.read
		cache.Set(string(slot.digest[:]), p.total)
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

// Report estimates based on the unmodified request, independently of the
// prompts and tool schemas added later by the compatibility layer.
func (r *Response) InputHeaders(h http.Header) {
	if r.cache == nil {
		return
	}
	h.Set("X-New-API-Input-Token-Estimate", strconv.Itoa(r.cache.estimate))
	if status := r.LocalCacheStatus(); status != "" {
		h.Set("X-New-API-Prompt-Cache", status)
		h.Set("X-New-API-Local-Cache-Read-Tokens", strconv.Itoa(r.cache.read))
		h.Set("X-New-API-Local-Cache-Write-Tokens", strconv.Itoa(r.cache.written))
	}
}

// ClientUsage is applied only after validation, never to the adaptor's
// settlement object. Keep the measured input total and prefer native counts.
func (r *Response) ClientUsage(event string, data []byte) []byte {
	p := r.cache
	if p == nil || p.read+p.written == 0 || r.read+r.written != 0 || r.iterations != nil ||
		(event != "" && event != "message_start" && event != "message_delta") {
		return data
	}
	path := "usage"
	if event == "message_start" {
		path = "message.usage"
	}
	usage := ojson.GetBytesNoCopy(data, path)
	if !usage.Get("input_tokens").Exists() || usage.Get("iterations").Exists() || usage.Get("cache_creation").Exists() {
		return data
	}
	n := int(usage.Get("input_tokens").Int())
	if n <= 0 {
		return data
	}
	read := min(n, p.read)
	written := min(n-read, p.written)
	var fields object
	if common.UnmarshalJsonStr(usage.Raw, &fields) != nil {
		return data
	}
	fields["input_tokens"] = n - read - written
	fields["cache_read_input_tokens"] = read
	fields["cache_creation_input_tokens"] = written
	fields["cache_source"] = "local_prefix_estimate"
	encoded, err := common.Marshal(fields)
	if err != nil || usage.Index <= 0 || usage.Index+len(usage.Raw) > len(data) {
		return data
	}
	out := make([]byte, 0, len(data)-len(usage.Raw)+len(encoded))
	out = append(out, data[:usage.Index]...)
	out = append(out, encoded...)
	return append(out, data[usage.Index+len(usage.Raw):]...)
}
