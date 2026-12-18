package modelfingerprint

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestNormalizeAlias(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"claude-sonnet-4.5", "claude-sonnet-4-5"},
		{"claude.sonnet.4.5", "claude-sonnet-4-5"},
		{"us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929"},
		{"anthropic.claude-opus-4-1-20250805-v1:0", "claude-opus-4-1-20250805"},
		{"global.anthropic.claude-opus-4-6-v1", "claude-opus-4-6"},
		{"claude-sonnet-4-5[1m]", "claude-sonnet-4-5"},
		{"claude-sonnet-4.5[1m]", "claude-sonnet-4-5"},
		{" CLaude-Sonnet-4-5-20250929 ", "claude-sonnet-4-5-20250929"},
		{"arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-5-20250929-v1:0", "claude-sonnet-4-5-20250929"},
		{"", ""},
	} {
		assert.Equal(t, tc.want, NormalizeAlias(tc.in), tc.in)
	}
}

func TestRegistryResolvesAliasesToCanonical(t *testing.T) {
	registry := Default()
	require.NotEmpty(t, registry.Models())

	for _, name := range []string{
		"claude-sonnet-4-5-20250929",
		"claude-sonnet-4-5",
		"claude-sonnet-4.5",
		"us.anthropic.claude-sonnet-4-5-20250929-v1:0",
		"anthropic.claude-sonnet-4-5-20250929-v1:0",
		"claude-sonnet-4-5[1m]",
	} {
		canonical, ok := registry.Canonical(name)
		require.True(t, ok, name)
		assert.Equal(t, "claude-sonnet-4-5-20250929", canonical, name)
	}

	for _, name := range []string{"claude-custom", "deepseek-3.2", "glm-5", "claude-ghost-9-9"} {
		_, ok := registry.Canonical(name)
		assert.False(t, ok, name)
	}
}

func TestRegistryAliasConflictsPreferCanonicalIDs(t *testing.T) {
	registry := Default()
	canonical, ok := registry.Canonical("claude-sonnet-4")
	require.True(t, ok)
	assert.Equal(t, "claude-sonnet-4-20250514", canonical,
		"the normalized ID must win over the stale claude-sonnet-4 alias of claude-sonnet-4-6")
}

func TestRegistryPoolModels(t *testing.T) {
	registry := Default()
	const canonical = "claude-sonnet-4-5-20250929"
	for pool, want := range map[string]string{
		"ccmax":   "claude-sonnet-4-5-20250929",
		"kiro":    "claude-sonnet-4.5",
		"bedrock": "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
	} {
		got, ok := registry.PoolModel(canonical, pool)
		require.True(t, ok, pool)
		assert.Equal(t, want, got, pool)
	}
	_, ok := registry.PoolModel("claude-unknown", "kiro")
	assert.False(t, ok)
}

func TestRegistryDisplayName(t *testing.T) {
	registry := Default()
	assert.Equal(t, "Claude Sonnet 4.5", registry.DisplayName("claude-sonnet-4.5"))
	assert.Equal(t, "unknown-model", registry.DisplayName("unknown-model"))
}

func TestNormalizeAliasLeavesNonClaudeNames(t *testing.T) {
	assert.Equal(t, "deepseek-3.2", NormalizeAlias("deepseek-3.2"))
	assert.Equal(t, "glm-5", NormalizeAlias("glm-5"))
	assert.Equal(t, "kimi-k3", NormalizeAlias("kimi-k3"))
	assert.Equal(t, "claude-3-7-sonnet", NormalizeAlias("claude-3-7-sonnet-latest"))
	assert.Equal(t, "claude-3-7-sonnet", NormalizeAlias("Claude-3.7-Sonnet-Latest"))
}

func TestRegistryLatestPreviewAndUnknownDates(t *testing.T) {
	registry := Default()

	canonical, ok := registry.Canonical("claude-3-7-sonnet-latest")
	require.True(t, ok)
	assert.Equal(t, "claude-3-7-sonnet-20250219", canonical)

	canonical, ok = registry.Canonical("claude-mythos-preview")
	require.True(t, ok)
	assert.Equal(t, "claude-mythos-preview", canonical)

	// An unregistered snapshot date is not folded into the registered family.
	_, ok = registry.Canonical("claude-sonnet-4-5-20990101")
	assert.False(t, ok)
	_, ok = registry.Canonical("claude-sonnet-4-5-20250101")
	assert.False(t, ok)

	bedrockID, ok := registry.PoolModel("claude-opus-4-6", "bedrock")
	require.True(t, ok)
	assert.Equal(t, "anthropic.claude-opus-4-6-v1", bedrockID)

	// mythos-preview is registered but has no pool mapping: callers must get
	// an explicit miss instead of silently falling back to the canonical ID.
	_, ok = registry.PoolModel("claude-mythos-preview", "bedrock")
	assert.False(t, ok)

	assert.True(t, ValidPool("kiro"))
	assert.False(t, ValidPool("nope"))
}

func TestPoolCapabilityMatrixResolution(t *testing.T) {
	registry := Default()
	const (
		sonnet = "claude-sonnet-4-5-20250929"
		opus   = "claude-opus-4-8"
	)

	assert.True(t, registry.SupportsCapability("ccmax", sonnet, "prompt_cache", nil))
	assert.True(t, registry.SupportsCapability("kiro", sonnet, "prompt_cache", nil))
	assert.True(t, registry.SupportsCapability("kiro", sonnet, "thinking", nil))
	assert.False(t, registry.SupportsCapability("kiro", opus, "context_1m", nil))
	// "per-model" is resolved through the model fingerprint.
	assert.True(t, registry.SupportsCapability("ccmax", opus, "context_1m", nil))
	assert.True(t, registry.SupportsCapability("bedrock", opus, "context_1m", nil))
	assert.False(t, registry.SupportsCapability("ccmax", opus, "safeguards", nil))
	assert.True(t, registry.SupportsCapability("bedrock", opus, "safeguards", nil))
	assert.False(t, registry.SupportsCapability("kiro", opus, "native_pdf", nil))
	assert.True(t, registry.SupportsCapability("ccmax", opus, "native_pdf", nil))

	// Explicit channel capabilities win in both directions.
	assert.False(t, registry.SupportsCapability("ccmax", opus, "prompt_cache", map[string]bool{"prompt_cache": false}))
	assert.True(t, registry.SupportsCapability("kiro", opus, "prompt_cache", map[string]bool{"prompt_cache": true}))

	// Unknown pool and reasoning-suffixed model names.
	assert.False(t, registry.SupportsCapability("", opus, "prompt_cache", nil))
	assert.True(t, registry.SupportsCapability("ccmax", opus+"-high", "context_1m", nil))

	assert.Equal(t, []string{"context_1m"},
		registry.MissingCapabilities("kiro", opus, nil, []string{"prompt_cache", "context_1m", "thinking"}))
	assert.Empty(t, registry.MissingCapabilities("bedrock", opus, nil, []string{"prompt_cache", "thinking", "safeguards"}))
}
