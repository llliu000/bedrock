package bedrock

import (
	"errors"
	"strconv"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/santhosh-tekuri/jsonschema/v6"
)

func (r *requestRules) compileSchema(s ojson.Result) (*jsonschema.Schema, error) {
	if !s.IsObject() || s.Get("type").Str != "object" || len(s.Raw) > 1<<20 {
		return nil, errors.New("expected a JSON schema with an object root")
	}
	var doc any
	if err := common.UnmarshalJsonStr(s.Raw, &doc); err != nil {
		return nil, errors.New("invalid JSON schema")
	}
	if err := r.schemaLimits(doc, 0); err != nil {
		return nil, err
	}
	// Do not let client-supplied references load local files or URLs.
	compiler := jsonschema.NewCompiler()
	compiler.UseLoader(jsonschema.SchemeURLLoader{})
	const location = "https://schema.invalid/messages.json"
	if err := compiler.AddResource(location, doc); err != nil {
		return nil, errors.New("invalid JSON schema resource")
	}
	schema, err := compiler.Compile(location)
	if err != nil {
		return nil, errors.New("invalid schema or external reference")
	}
	return schema, nil
}

// The Messages limits apply across the output schema and all strict tools.
func (r *requestRules) schemaLimits(value any, depth int) error {
	if depth > 64 {
		return errors.New("schema nesting limit exceeded")
	}
	switch node := value.(type) {
	case []any:
		for _, child := range node {
			if err := r.schemaLimits(child, depth+1); err != nil {
				return err
			}
		}
	case map[string]any:
		if _, ok := node["anyOf"]; ok {
			r.unions++
		} else if _, ok := node["type"].([]any); ok {
			r.unions++
		}
		if props, ok := node["properties"].(map[string]any); ok {
			required := map[string]bool{}
			names, _ := node["required"].([]any)
			for _, name := range names {
				if key, ok := name.(string); ok {
					required[key] = true
				}
			}
			for name := range props {
				if !required[name] {
					r.optional++
				}
			}
		}
		if r.optional > 24 || r.unions > 16 {
			return errors.New("schema exceeds optional parameter or union limits")
		}
		for key, child := range node {
			switch key {
			case "properties", "$defs", "definitions", "patternProperties":
				entries, _ := child.(map[string]any)
				for _, entry := range entries {
					if err := r.schemaLimits(entry, depth+1); err != nil {
						return err
					}
				}
			case "items", "anyOf", "allOf", "oneOf", "additionalProperties", "prefixItems":
				if err := r.schemaLimits(child, depth+1); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func (r *requestRules) contextManagement(management ojson.Result, adaptive bool) error {
	if fields(management, "edits") != nil || !management.Get("edits").IsArray() {
		return errors.New("context_management.edits must be an array")
	}
	seen := make(map[string]bool)
	for i, edit := range management.Get("edits").Array() {
		kind := edit.Get("type").Str
		if seen[kind] {
			return errors.New("duplicate context management strategy")
		}
		seen[kind] = true
		if kind != "compact_20260112" && !r.betas["context-management-2025-06-27"] {
			return errors.New("missing context management beta")
		}
		switch kind {
		case "clear_thinking_20251015":
			if i != 0 || fields(edit, "type keep") != nil {
				return errors.New("clear_thinking must be the first context edit")
			}
			keep := edit.Get("keep")
			if keep.Exists() && keep.Str != "all" && !quantity(keep, "thinking_turns", 1) {
				return errors.New("invalid clear_thinking.keep")
			}
		case "clear_tool_uses_20250919":
			if err := fields(edit, "type trigger keep clear_at_least clear_tool_inputs exclude_tools"); err != nil {
				return err
			}
			if v := edit.Get("trigger"); v.Exists() && !quantity(v, "input_tokens", 1) && !quantity(v, "tool_uses", 1) {
				return errors.New("invalid tool clearing trigger")
			}
			if v := edit.Get("keep"); v.Exists() && !quantity(v, "tool_uses", 0) {
				return errors.New("invalid clear_tool_uses.keep")
			}
			if v := edit.Get("clear_at_least"); v.Exists() && !quantity(v, "input_tokens", 1) {
				return errors.New("invalid clear_at_least")
			}
			if v := edit.Get("clear_tool_inputs"); v.Exists() && v.Type != ojson.True && v.Type != ojson.False {
				return errors.New("invalid clear_tool_inputs")
			}
			if v := edit.Get("exclude_tools"); v.Exists() {
				if !v.IsArray() {
					return errors.New("exclude_tools must be a list")
				}
				for _, name := range v.Array() {
					if name.Str == "" {
						return errors.New("invalid exclude_tools entry")
					}
				}
			}
		case "compact_20260112":
			if !adaptive || !r.betas["compact-2026-01-12"] {
				return errors.New("unsupported compaction model or missing beta")
			}
			if err := fields(edit, "type trigger pause_after_compaction instructions"); err != nil {
				return err
			}
			if trigger := edit.Get("trigger"); trigger.Exists() && !quantity(trigger, "input_tokens", 50000) {
				return errors.New("compaction trigger must be at least 50000 input tokens")
			}
			if pause := edit.Get("pause_after_compaction"); pause.Exists() && pause.Type != ojson.False && pause.Type != ojson.True {
				return errors.New("invalid pause_after_compaction")
			}
			if v := edit.Get("instructions"); v.Exists() && v.Type != ojson.String {
				return errors.New("invalid compaction instructions")
			}
			r.compactEdit = true
		default:
			return errors.New("unsupported context management edit")
		}
	}
	return nil
}

func quantity(obj ojson.Result, kind string, minimum uint64) bool {
	value, err := strconv.ParseUint(obj.Get("value").Raw, 10, 31)
	return err == nil && value >= minimum && obj.Get("type").Str == kind && fields(obj, "type value") == nil
}

type document struct {
	pdf   bool
	limit int
	cited bool
}

func (r *requestRules) citation(c ojson.Result) error {
	index, err := strconv.ParseUint(c.Get("document_index").Raw, 10, 31)
	if err != nil || index >= uint64(len(r.documents)) || !r.documents[index].cited {
		return errors.New("citation references an unavailable document")
	}
	doc := r.documents[index]
	unit, minimum, limit := "char", 0, doc.limit
	if doc.pdf {
		unit, minimum, limit = "page", 1, doc.limit+1
	}
	field := unit + "_index"
	if doc.pdf && (c.Get("start_page_number").Exists() || c.Get("end_page_number").Exists()) {
		field = "page_number"
	}
	start, e1 := strconv.Atoi(c.Get("start_" + field).Raw)
	end, e2 := strconv.Atoi(c.Get("end_" + field).Raw)
	if c.Get("type").Str != unit+"_location" || e1 != nil || e2 != nil || start < minimum || start >= end || end > limit {
		return errors.New("invalid document citation range")
	}
	return nil
}
