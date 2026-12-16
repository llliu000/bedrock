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
	digest                        hash.Hash
	model                         string
	minimum, total, read, written int
	pending                       strings.Builder
	recent                        [20]struct {
		digest [sha256.Size]byte
		end    int
	}
	count int
}

func (r *Response) cachePrefixes() error {
	req := r.rules.request
	p := &r.local.cache
	p.model = r.rules.model
	p.minimum = 1024
	switch {
	case strings.HasPrefix(p.model, "claude-opus-4-5"), strings.HasPrefix(p.model, "claude-opus-4-6"), strings.HasPrefix(p.model, "claude-opus-4-7"), strings.HasPrefix(p.model, "claude-haiku-4-5"):
		p.minimum = 4096
	case r.rules.claude5() && p.model != "claude-sonnet-5":
		p.minimum = 512
	}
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
	p.pending.Reset()
	p.digest = nil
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
	if p.total >= p.minimum {
		p.written = p.total - p.read
		cache.Set(string(slot.digest[:]), p.total)
	}
	return nil
}

func (r *Response) LocalCacheStatus() string {
	if r.local == nil || r.rules.breakpoints == 0 {
		return ""
	}
	p := &r.local.cache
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
