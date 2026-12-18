// Package modelfingerprint keeps the single model registry shared by the relay
// and the model listing. A canonical model ID is the only public identity:
// client aliases (Kiro dotted names, dated snapshots, Bedrock model IDs, the
// "[1m]" shorthand) all normalize to it, and each entry carries the upstream
// names of the pools it may route to plus its capability profile.
package modelfingerprint

import (
	_ "embed"
	"strings"
	"sync"

	"github.com/QuantumNous/new-api/common"
)

//go:embed fingerprints.json
var registryJSON []byte

// PoolModels lists the upstream model name a canonical model uses in each pool.
type PoolModels struct {
	CCMAX   string `json:"ccmax"`
	Kiro    string `json:"kiro"`
	Bedrock string `json:"bedrock"`
}

// Model is one registered model fingerprint.
type Model struct {
	CanonicalID     string         `json:"canonical_id"`
	NormalizedID    string         `json:"normalized_id"`
	DisplayName     string         `json:"display_name"`
	ContextWindow   int            `json:"context_window"`
	MaxOutputTokens int            `json:"max_output_tokens"`
	ReasoningLevels []string       `json:"reasoning_levels"`
	Aliases         []string       `json:"aliases"`
	Pools           PoolModels     `json:"pools"`
	Capabilities    map[string]any `json:"capabilities,omitempty"`
}

type registryFile struct {
	Version              string                    `json:"version"`
	CapabilityProfile    string                    `json:"capability_profile"`
	PoolCapabilityMatrix map[string]map[string]any `json:"pool_capability_matrix"`
	Models               []*Model                  `json:"models"`
}

// Registry resolves client-facing model names to canonical fingerprints.
type Registry struct {
	version  string
	profile  string
	poolCaps map[string]map[string]any
	models   []*Model
	byName   map[string]*Model // lower-cased canonical ID -> model
	byAlias  map[string]*Model // NormalizeAlias(name) -> model
}

var (
	loadOnce        sync.Once
	defaultRegistry *Registry
)

// Default returns the embedded registry. It is immutable after loading.
func Default() *Registry {
	loadOnce.Do(func() {
		registry, err := load(registryJSON)
		if err != nil {
			// The embedded JSON is compiled into the binary; a parse failure is
			// a programming error. Keep a usable empty registry instead of
			// panicking so callers can fall back to legacy name handling.
			common.SysError("failed to load model fingerprint registry: " + err.Error())
			defaultRegistry = &Registry{
				byName:  map[string]*Model{},
				byAlias: map[string]*Model{},
			}
			return
		}
		defaultRegistry = registry
	})
	return defaultRegistry
}

func load(data []byte) (*Registry, error) {
	var file registryFile
	if err := common.Unmarshal(data, &file); err != nil {
		return nil, err
	}
	r := &Registry{
		version:  file.Version,
		profile:  file.CapabilityProfile,
		poolCaps: file.PoolCapabilityMatrix,
		byName:   make(map[string]*Model, len(file.Models)),
		byAlias:  make(map[string]*Model, len(file.Models)*4),
	}
	claim := func(alias string, model *Model) {
		key := NormalizeAlias(alias)
		if key == "" {
			return
		}
		if _, exists := r.byAlias[key]; !exists {
			r.byAlias[key] = model
		}
	}
	for _, model := range file.Models {
		if model == nil || strings.TrimSpace(model.CanonicalID) == "" {
			continue
		}
		r.models = append(r.models, model)
		r.byName[strings.ToLower(strings.TrimSpace(model.CanonicalID))] = model
	}
	// Canonical IDs and normalized IDs win any alias conflict, then pool
	// names, then the free-form alias list.
	for _, model := range r.models {
		claim(model.CanonicalID, model)
		claim(model.NormalizedID, model)
	}
	for _, model := range r.models {
		claim(model.Pools.CCMAX, model)
		claim(model.Pools.Kiro, model)
		claim(model.Pools.Bedrock, model)
	}
	for _, model := range r.models {
		for _, alias := range model.Aliases {
			claim(alias, model)
		}
	}
	return r, nil
}

// NormalizeAlias converts a Claude model name into its lookup form: trimmed,
// lower-cased, ARN path prefix removed, the "[1m]" shorthand stripped,
// provider regions and the "anthropic." prefix removed, dotted versions turned
// into hyphens, and model version suffixes ("-v1:0", ":0", "-v1", "-latest")
// dropped. Names that are not Claude models keep their original spelling
// (deepseek-3.2 is not turned into deepseek-3-2).
func NormalizeAlias(raw string) string {
	s := strings.TrimSpace(strings.ToLower(raw))
	if s == "" {
		return ""
	}
	if i := strings.LastIndexByte(s, '/'); i >= 0 {
		s = s[i+1:]
	}
	for {
		trimmed := strings.TrimSpace(s)
		rest, ok := strings.CutSuffix(trimmed, "[1m]")
		if !ok {
			break
		}
		s = strings.TrimSpace(rest)
	}
	for _, prefix := range []string{"us.", "eu.", "global.", "apac.", "jp.", "au."} {
		if rest, ok := strings.CutPrefix(s, prefix+"anthropic."); ok {
			s = rest
			break
		}
	}
	s = strings.TrimPrefix(s, "anthropic.")
	if !strings.HasPrefix(s, "claude-") && !strings.HasPrefix(s, "claude.") {
		return strings.TrimSpace(s)
	}
	s = strings.ReplaceAll(s, ".", "-")
	for {
		before := s
		for _, suffix := range []string{":0", "-v1", "-v2", "-v3", "-latest"} {
			s = strings.TrimSuffix(s, suffix)
		}
		if s == before {
			break
		}
	}
	return strings.TrimSpace(s)
}

// Lookup resolves a client or upstream model name to its fingerprint.
func (r *Registry) Lookup(raw string) (*Model, bool) {
	if r == nil {
		return nil, false
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, false
	}
	if model, ok := r.byName[strings.ToLower(trimmed)]; ok {
		return model, true
	}
	normalized := NormalizeAlias(trimmed)
	if model, ok := r.byAlias[normalized]; ok {
		return model, true
	}
	return nil, false
}

// Canonical returns the canonical ID for a client or upstream model name.
func (r *Registry) Canonical(raw string) (string, bool) {
	model, ok := r.Lookup(raw)
	if !ok {
		return "", false
	}
	return model.CanonicalID, true
}

// Canonical resolves a model name through the embedded registry.
func Canonical(raw string) (string, bool) {
	return Default().Canonical(raw)
}

// ValidPool reports whether pool is a known upstream pool name.
func ValidPool(pool string) bool {
	switch strings.ToLower(strings.TrimSpace(pool)) {
	case "ccmax", "kiro", "bedrock":
		return true
	default:
		return false
	}
}

// PoolModel returns the upstream model name a canonical model uses in pool.
func PoolModel(canonical, pool string) (string, bool) {
	return Default().PoolModel(canonical, pool)
}

// Resolve returns the registered model for a client or upstream model name.
func Resolve(raw string) (*Model, bool) {
	return Default().Lookup(raw)
}

// DisplayNameOf returns the display name for a model name.
func DisplayNameOf(raw string) string {
	return Default().DisplayName(raw)
}

// PoolModel returns the upstream model name a canonical model uses in pool.
func (r *Registry) PoolModel(canonical, pool string) (string, bool) {
	if r == nil {
		return "", false
	}
	model, ok := r.byName[strings.ToLower(strings.TrimSpace(canonical))]
	if !ok {
		model, ok = r.Lookup(canonical)
	}
	if !ok {
		return "", false
	}
	switch strings.ToLower(strings.TrimSpace(pool)) {
	case "ccmax":
		return model.Pools.CCMAX, model.Pools.CCMAX != ""
	case "kiro":
		return model.Pools.Kiro, model.Pools.Kiro != ""
	case "bedrock":
		return model.Pools.Bedrock, model.Pools.Bedrock != ""
	default:
		return "", false
	}
}

// DisplayName returns the registered display name, or raw when unregistered.
func (r *Registry) DisplayName(raw string) string {
	if model, ok := r.Lookup(raw); ok && model.DisplayName != "" {
		return model.DisplayName
	}
	return raw
}

// Models returns the registered models in registry order.
func (r *Registry) Models() []*Model {
	if r == nil {
		return nil
	}
	return r.models
}

// Profile returns the capability profile name of the registry.
func (r *Registry) Profile() string {
	if r == nil {
		return ""
	}
	return r.profile
}

// PoolCapabilities returns the declared capability matrix for a pool.
func (r *Registry) PoolCapabilities(pool string) map[string]any {
	if r == nil {
		return nil
	}
	return r.poolCaps[strings.ToLower(strings.TrimSpace(pool))]
}

// capabilityMatrixKeys lists the pool capability matrix keys that may carry
// a capability, including the historical aliases of the same feature.
func capabilityMatrixKeys(capability string) []string {
	switch capability {
	case "native_pdf":
		return []string{"native_pdf", "pdf_native"}
	case "fallback_on_5xx":
		return []string{"fallback_on_5xx", "fallback"}
	default:
		return []string{capability}
	}
}

// lookupModelForCapability resolves a model name, tolerating reasoning effort
// suffixes that the channel filter receives before suffix stripping.
func (r *Registry) lookupModelForCapability(name string) (*Model, bool) {
	if model, ok := r.Lookup(name); ok {
		return model, true
	}
	trimmed := strings.TrimSpace(name)
	for _, suffix := range []string{"-max", "-xhigh", "-high", "-medium", "-low", "-minimal"} {
		if base, ok := strings.CutSuffix(trimmed, suffix); ok {
			if model, ok := r.Lookup(base); ok {
				return model, true
			}
		}
	}
	return nil, false
}

// SupportsCapability reports whether a channel satisfies a capability for a
// model. An explicit channel capability (true or false) always wins; without
// one, the pool capability matrix decides. Matrix values of "per-model" or
// "model-dependent" defer to the model fingerprint, and open-ended values such
// as "verify" mean unsupported. An undeclared pool or capability is false.
func (r *Registry) SupportsCapability(pool, modelName, capability string, explicit map[string]bool) bool {
	if r == nil {
		return false
	}
	if supported, ok := explicit[capability]; ok {
		return supported
	}
	pool = strings.ToLower(strings.TrimSpace(pool))
	if pool == "" {
		return false
	}
	matrix := r.poolCaps[pool]
	if matrix == nil {
		return false
	}
	var value any
	found := false
	for _, key := range capabilityMatrixKeys(capability) {
		if value, found = matrix[key]; found {
			break
		}
	}
	if !found {
		return false
	}
	switch typed := value.(type) {
	case bool:
		return typed
	case string:
		switch strings.ToLower(strings.TrimSpace(typed)) {
		case "yes", "true", "supported":
			return true
		case "no", "false", "none", "":
			return false
		}
	}
	model, ok := r.lookupModelForCapability(modelName)
	if !ok {
		return false
	}
	if modelCapability, ok := model.Capabilities[capability]; ok {
		switch typed := modelCapability.(type) {
		case bool:
			return typed
		case string:
			switch strings.ToLower(strings.TrimSpace(typed)) {
			case "yes", "true":
				return true
			}
		}
	}
	return false
}

// SupportsCapability resolves through the embedded registry.
func SupportsCapability(pool, modelName, capability string, explicit map[string]bool) bool {
	return Default().SupportsCapability(pool, modelName, capability, explicit)
}

// MissingCapabilities returns the required capabilities a channel does not
// satisfy for the model. An empty result means the channel satisfies all of
// them.
func (r *Registry) MissingCapabilities(pool, modelName string, explicit map[string]bool, required []string) []string {
	var missing []string
	for _, capability := range required {
		if !r.SupportsCapability(pool, modelName, capability, explicit) {
			missing = append(missing, capability)
		}
	}
	return missing
}

// MissingCapabilities resolves through the embedded registry.
func MissingCapabilities(pool, modelName string, explicit map[string]bool, required []string) []string {
	return Default().MissingCapabilities(pool, modelName, explicit, required)
}
