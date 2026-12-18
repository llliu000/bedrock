package bedrock

import (
	"encoding/hex"
	"strconv"
	"time"

	"github.com/QuantumNous/new-api/common"
)

const prefixCacheKeyPrefix = "newapi:bedrock:prefix:"

// prefixCacheStore is the cross-instance boundary for prefix token counts.
// Values are token counts only: no prompt text or completion is stored.
type prefixCacheStore interface {
	Get(key string, long bool) (int, bool)
	Set(key string, tokens int, long bool)
}

// redisPrefixCacheStore keeps prefix boundaries in the shared Redis so every
// gateway instance sees the same prefixes. Failures are ignored: the local
// cache remains the fallback.
type redisPrefixCacheStore struct{}

func (redisPrefixCacheStore) Get(key string, long bool) (int, bool) {
	value, err := common.RedisGet(redisPrefixCacheKey(key, long))
	if err != nil {
		return 0, false
	}
	tokens, err := strconv.Atoi(value)
	if err != nil || tokens < 0 {
		return 0, false
	}
	return tokens, true
}

func (redisPrefixCacheStore) Set(key string, tokens int, long bool) {
	_ = common.RedisSet(redisPrefixCacheKey(key, long), strconv.Itoa(tokens), prefixCacheTTL(long))
}

func redisPrefixCacheKey(key string, long bool) string {
	ttl := "5m:"
	if long {
		ttl = "1h:"
	}
	return prefixCacheKeyPrefix + ttl + hex.EncodeToString([]byte(key))
}

func prefixCacheTTL(long bool) time.Duration {
	if long {
		return time.Hour
	}
	return 5 * time.Minute
}

// Overridable for tests; production uses the shared Redis client when the
// server has Redis enabled.
var prefixCacheRemote prefixCacheStore = redisPrefixCacheStore{}
var prefixCacheRemoteEnabled = func() bool {
	return common.RedisEnabled && common.RDB != nil
}

func prefixCacheGet(key string, long bool) (int, bool) {
	if prefixCacheRemoteEnabled() {
		if tokens, ok := prefixCacheRemote.Get(key, long); ok {
			return tokens, true
		}
	}
	cache := shortPrefixes
	if long {
		cache = longPrefixes
	}
	tokens, hit, _ := cache.Get(key)
	return tokens, hit
}

func prefixCacheSet(key string, tokens int, long bool) {
	cache := shortPrefixes
	if long {
		cache = longPrefixes
	}
	cache.Set(key, tokens)
	if prefixCacheRemoteEnabled() {
		prefixCacheRemote.Set(key, tokens, long)
	}
}
