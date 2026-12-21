package helper

import (
	"errors"
	"fmt"
	"strings"

	rootcommon "github.com/QuantumNous/new-api/common"
	relaycommon "github.com/QuantumNous/new-api/relay/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
	"github.com/QuantumNous/new-api/setting/modelfingerprint"
	hostreasoning "github.com/QuantumNous/new-api/setting/reasoning"
	"github.com/gin-gonic/gin"
)

// canonicalModelName resolves a client model name to its fingerprint canonical
// ID. Names carrying a reasoning suffix stay unregistered here: the reasoning
// suffix helper owns those, including the base name sent upstream.
func canonicalModelName(name string) (string, bool) {
	if canonical, ok := modelfingerprint.Canonical(name); ok {
		return canonical, true
	}
	base := hostreasoning.BaseModelName(name)
	if base == "" {
		return "", false
	}
	if trimmed, _, _ := hostreasoning.TrimEffortSuffixWithSuffixes(base, hostreasoning.EffortSuffixes); trimmed != "" {
		base = trimmed
	}
	return modelfingerprint.Canonical(base)
}

// sameFingerprint reports whether an upstream model name resolves to canonical.
func sameFingerprint(upstream, canonical string) bool {
	if got, ok := canonicalModelName(upstream); ok {
		return got == canonical
	}
	if base := hostreasoning.BaseModelName(upstream); base != "" && base != upstream {
		if got, ok := canonicalModelName(base); ok {
			return got == canonical
		}
	}
	return modelfingerprint.NormalizeAlias(upstream) == canonical
}

func ModelMappedHelper(c *gin.Context, info *relaycommon.RelayInfo, request dto.Request) error {
	if info.ChannelMeta == nil {
		info.ChannelMeta = &relaycommon.ChannelMeta{}
	}

	originModel := info.OriginModelName
	if originModel == "" {
		originModel = info.UpstreamModelName
	}
	canonical, hasCanonical := canonicalModelName(originModel)

	// map model name
	modelMapping := c.GetString("model_mapping")
	mappedModel := ""
	if modelMapping != "" && modelMapping != "{}" {
		modelMap := make(map[string]string)
		err := rootcommon.Unmarshal([]byte(modelMapping), &modelMap)
		if err != nil {
			return fmt.Errorf("unmarshal_model_mapping_failed")
		}

		// 支持链式模型重定向，最终使用链尾的模型
		// Resolve a mapping chain starting from start, or return the input.
		resolveChain := func(start string) (string, bool, error) {
			currentModel := start
			visitedModels := map[string]bool{currentModel: true}
			mapped := false
			for {
				next, exists := modelMap[currentModel]
				baseModel := hostreasoning.BaseModelName(currentModel)
				if (!exists || next == "") && baseModel != currentModel {
					next, exists = modelMap[baseModel]
				}
				if !exists || next == "" {
					break
				}
				// 模型重定向循环检测，避免无限循环
				if visitedModels[next] {
					if next == currentModel {
						return currentModel, mapped, nil
					}
					return "", false, errors.New("model_mapping_contains_cycle")
				}
				visitedModels[next] = true
				currentModel = next
				mapped = true
			}
			return currentModel, mapped, nil
		}

		// The client's exact name wins; otherwise the canonical ID may be
		// mapped (so aliases such as claude-sonnet-4.5 follow the same
		// channel mapping as claude-sonnet-4-5-20250929).
		next, mapped, err := resolveChain(originModel)
		if err != nil {
			return err
		}
		if !mapped && hasCanonical && canonical != originModel {
			next, mapped, err = resolveChain(canonical)
			if err != nil {
				return err
			}
		}
		if mapped {
			mappedModel = next
		}
	}

	// Only an explicitly configured pool maps through the registry. Without a
	// pool (and without model_mapping) the upstream model name stays exactly
	// as the channel received it: existing Kiro dotted channels keep
	// "claude-sonnet-4.5" instead of being rewritten to a dated snapshot.
	poolName := strings.TrimSpace(info.ChannelSetting.Pool)
	if mappedModel == "" && poolName != "" {
		if !modelfingerprint.ValidPool(poolName) {
			return fmt.Errorf("unsupported model pool %q", poolName)
		}
		if !hasCanonical {
			return fmt.Errorf("model %q is not registered for pool %s", originModel, poolName)
		}
		poolModel, ok := modelfingerprint.Default().PoolModel(canonical, poolName)
		if !ok || strings.TrimSpace(poolModel) == "" {
			return fmt.Errorf("model %s has no %s upstream model", canonical, poolName)
		}
		mappedModel = poolModel
	}

	if mappedModel != "" {
		// A channel must not silently serve a different fingerprint than the
		// one the client requested, unless the operator explicitly lifted the
		// restriction for this channel.
		if hasCanonical && !info.ChannelSetting.AllowCrossFingerprintMapping && !sameFingerprint(mappedModel, canonical) {
			return fmt.Errorf("model_mapping maps %s to a different model", originModel)
		}
		info.UpstreamModelName = mappedModel
		info.IsModelMapped = true
	}

	if request != nil {
		request.SetModelName(info.UpstreamModelName)
	}
	return nil
}
