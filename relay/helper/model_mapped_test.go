package helper

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func modelMappedFixture(t *testing.T, origin string, settings dto.ChannelSettings) (*gin.Context, *relaycommon.RelayInfo, *dto.ClaudeRequest) {
	t.Helper()
	gin.SetMode(gin.TestMode)
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(`{"model":"`+origin+`"}`))
	info := &relaycommon.RelayInfo{
		OriginModelName: origin,
		ChannelMeta: &relaycommon.ChannelMeta{
			UpstreamModelName: origin,
			ChannelSetting:    settings,
		},
	}
	req := &dto.ClaudeRequest{Model: origin}
	return c, info, req
}

func TestModelMappedHelperKeepsUnconfiguredNames(t *testing.T) {
	for _, origin := range []string{
		"claude-sonnet-4.5",
		"claude-sonnet-4-5-20250929",
		"claude-3-7-sonnet-latest",
	} {
		t.Run(origin, func(t *testing.T) {
			c, info, req := modelMappedFixture(t, origin, dto.ChannelSettings{})
			require.NoError(t, ModelMappedHelper(c, info, req))
			// No pool and no model_mapping: the upstream still receives the
			// channel's model name unchanged (Kiro dotted names must survive).
			assert.Equal(t, origin, info.UpstreamModelName)
			assert.Equal(t, origin, req.Model)
			assert.False(t, info.IsModelMapped)
		})
	}
}

func TestModelMappedHelperPoolMapping(t *testing.T) {
	for _, tc := range []struct {
		origin string
		pool   string
		want   string
	}{
		{"claude-sonnet-4.5", "kiro", "claude-sonnet-4.5"},
		{"claude-sonnet-4-5-20250929", "kiro", "claude-sonnet-4.5"},
		{"claude-sonnet-4.5", "ccmax", "claude-sonnet-4-5-20250929"},
		{"claude-sonnet-4.5", "bedrock", "us.anthropic.claude-sonnet-4-5-20250929-v1:0"},
		{"claude-opus-4-8-high", "kiro", "claude-opus-4.8"},
		{"claude-opus-4-8-high", "ccmax", "claude-opus-4-8"},
	} {
		t.Run(tc.pool+"/"+tc.origin, func(t *testing.T) {
			c, info, req := modelMappedFixture(t, tc.origin, dto.ChannelSettings{Pool: tc.pool})
			require.NoError(t, ModelMappedHelper(c, info, req))
			assert.Equal(t, tc.want, info.UpstreamModelName)
			assert.Equal(t, tc.want, req.Model)
			assert.True(t, info.IsModelMapped)
		})
	}
}

func TestModelMappedHelperPoolWithoutModelIsAnError(t *testing.T) {
	c, info, req := modelMappedFixture(t, "claude-mythos-preview", dto.ChannelSettings{Pool: "bedrock"})
	err := ModelMappedHelper(c, info, req)
	require.ErrorContains(t, err, "no bedrock upstream model")

	c, info, req = modelMappedFixture(t, "claude-unknown", dto.ChannelSettings{Pool: "kiro"})
	err = ModelMappedHelper(c, info, req)
	require.ErrorContains(t, err, "not registered for pool")

	c, info, req = modelMappedFixture(t, "claude-sonnet-4.5", dto.ChannelSettings{Pool: "nope"})
	err = ModelMappedHelper(c, info, req)
	require.ErrorContains(t, err, "unsupported model pool")
}

func TestModelMappedHelperExplicitMappingStillWins(t *testing.T) {
	c, info, req := modelMappedFixture(t, "claude-sonnet-4-5-20250929", dto.ChannelSettings{Pool: "ccmax"})
	c.Set("model_mapping", `{"claude-sonnet-4-5-20250929":"claude-sonnet-4.5"}`)
	require.NoError(t, ModelMappedHelper(c, info, req))
	assert.Equal(t, "claude-sonnet-4.5", info.UpstreamModelName)
	assert.True(t, info.IsModelMapped)

	// A mapping to a different fingerprint is rejected.
	c, info, req = modelMappedFixture(t, "claude-sonnet-4-5-20250929", dto.ChannelSettings{})
	c.Set("model_mapping", `{"claude-sonnet-4-5-20250929":"claude-opus-4-8"}`)
	err := ModelMappedHelper(c, info, req)
	require.ErrorContains(t, err, "different model")
}

func TestModelMappedHelperCrossFingerprintSwitch(t *testing.T) {
	// Default: a mapping to another fingerprint or an unregistered upstream
	// name stays refused.
	c, info, req := modelMappedFixture(t, "claude-sonnet-4-5-20250929", dto.ChannelSettings{})
	c.Set("model_mapping", `{"claude-sonnet-4-5-20250929":"custom-upstream-v1"}`)
	err := ModelMappedHelper(c, info, req)
	require.ErrorContains(t, err, "different model")

	// Explicit opt-in allows the operator to bind the channel to a custom
	// upstream name.
	c, info, req = modelMappedFixture(t, "claude-sonnet-4-5-20250929", dto.ChannelSettings{AllowCrossFingerprintMapping: true})
	c.Set("model_mapping", `{"claude-sonnet-4-5-20250929":"custom-upstream-v1"}`)
	require.NoError(t, ModelMappedHelper(c, info, req))
	assert.Equal(t, "custom-upstream-v1", info.UpstreamModelName)
	assert.Equal(t, "custom-upstream-v1", req.Model)
	assert.True(t, info.IsModelMapped)

	// The switch also admits a mapping to a different registered fingerprint.
	c, info, req = modelMappedFixture(t, "claude-sonnet-4-5-20250929", dto.ChannelSettings{AllowCrossFingerprintMapping: true})
	c.Set("model_mapping", `{"claude-sonnet-4-5-20250929":"claude-opus-4-8"}`)
	require.NoError(t, ModelMappedHelper(c, info, req))
	assert.Equal(t, "claude-opus-4-8", info.UpstreamModelName)
}
