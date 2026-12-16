package bedrock

import (
	"bytes"
	"encoding/base64"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/MoeForge/moego/ojson"
)

// Bedrock orders cache checkpoints by tools, system, then messages.
func (r *requestRules) checkpoint(control ojson.Result) error {
	if !control.Exists() {
		return nil
	}
	if fields(control, "type ttl") != nil || control.Get("type").Str != "ephemeral" {
		return errors.New("invalid cache_control")
	}
	ttl := control.Get("ttl")
	if ttl.Exists() && ttl.Str != "5m" && ttl.Str != "1h" {
		return errors.New("invalid cache_control.ttl")
	}
	if ttl.Str == "1h" && r.lastTTL == "5m" {
		return errors.New("1h cache checkpoints must precede 5m checkpoints")
	}
	r.lastTTL = "5m"
	if ttl.Str == "1h" {
		r.lastTTL = "1h"
	}
	r.breakpoints++
	if r.breakpoints > 4 {
		return errors.New("at most four cache checkpoints are allowed")
	}
	return nil
}

func (r *requestRules) content(body ojson.Result) error {
	tools := body.Get("tools")
	if tools.Exists() && !tools.IsArray() {
		return errors.New("tools must be an array")
	}
	active := false
	definitions := tools.Array()
	for _, tool := range definitions {
		if err := r.tool(tool); err != nil {
			return err
		}
		for _, member := range toolsetMembers(tool.Get("type").Str) {
			options := tool.Get("configs." + member)
			if options.Get("enabled").Type == ojson.False {
				continue
			}
			if _, exists := r.tools[member]; exists {
				return errors.New("duplicate toolset member")
			}
			r.tools[member] = options.Get("defer_loading").Bool()
		}
		if name := tool.Get("name").Str; name != "" {
			if _, exists := r.tools[name]; exists {
				return errors.New("duplicate tool name")
			}
			r.tools[name] = tool.Get("defer_loading").Bool()
		}
		active = active || !tool.Get("defer_loading").Bool()
		if err := r.checkpoint(tool.Get("cache_control")); err != nil {
			return err
		}
	}
	// A later system block can make a deferred definition available for
	// this turn. Check the active set after processing those changes.
	changed := make(map[string]bool)
	if choice := body.Get("tool_choice"); choice.Exists() {
		if err := fields(choice, "type name disable_parallel_tool_use"); err != nil {
			return err
		}
		if v := choice.Get("disable_parallel_tool_use"); v.Exists() && v.Type != ojson.False && v.Type != ojson.True {
			return errors.New("invalid disable_parallel_tool_use")
		}
		switch choice.Get("type").Str {
		case "tool", "any":
			if mode := body.Get("thinking.type").Str; mode == "enabled" || mode == "adaptive" {
				return errors.New("thinking does not support forced tool use")
			}
		case "auto", "none":
		default:
			return errors.New("invalid tool_choice")
		}
	}
	if system := body.Get("system"); system.Exists() && system.Type != ojson.String {
		if !system.IsArray() {
			return errors.New("invalid system prompt")
		}
		for _, block := range system.Array() {
			if err := fields(block, "type text cache_control"); err != nil {
				return err
			}
			if block.Get("type").Str != "text" || block.Get("text").Type != ojson.String {
				return errors.New("expected system text")
			}
			if err := r.checkpoint(block.Get("cache_control")); err != nil {
				return err
			}
		}
	}
	messages := body.Get("messages").Array()
	var last ojson.Result
	for i, message := range messages {
		if err := fields(message, "role content output_config"); err != nil {
			return err
		}
		role := message.Get("role").Str
		switch role {
		case "user", "assistant":
		case "system":
			if i == 0 {
				return errors.New("invalid mid-conversation system message")
			}
			prev := messages[i-1]
			afterTool := prev.Get("role").Str == "assistant" && strings.HasSuffix(prev.Get("content.@reverse.0.type").Str, "_tool_result")
			if prev.Get("role").Str != "user" && !afterTool || i+1 < len(messages) && messages[i+1].Get("role").Str != "assistant" {
				return errors.New("invalid system message placement")
			}
		default:
			return errors.New("unsupported message role")
		}
		content := message.Get("content")
		if config := message.Get("output_config"); config.Exists() {
			if role != "system" || !r.betas["mid-conversation-output-config-2026-07-01"] || fields(config, "effort") != nil || config.Get("effort").Str == "" {
				return errors.New("invalid per-turn effort")
			}
			if err := validateEffort(config.Get("effort")); err != nil {
				return err
			}
			if r.fixedEffort != "" && config.Get("effort").Str != string(r.fixedEffort) {
				return errors.New("output_config.effort cannot change between turns when up-front thinking is off")
			}
			if content.IsArray() && len(content.Array()) == 0 {
				continue
			}
		}
		if content.Type == ojson.String && content.Str != "" {
			last = ojson.Result{}
			continue
		}
		blocks := content.Array()
		if !content.IsArray() || len(blocks) == 0 {
			return errors.New("expected non-empty message content")
		}
		for j, block := range blocks {
			if block.Get("type").Str == "compaction" && block.Get("signature").Exists() && (i != 0 || j != 0) {
				return errors.New("signed compaction must be the first block")
			}
			if err := r.block(role, block); err != nil {
				return err
			}
			switch block.Get("type").Str {
			case "tool_addition", "tool_removal":
				name := block.Get("tool.name").Str
				if name == "" {
					name = block.Get("tool.definition.name").Str
				}
				changed[name] = block.Get("type").Str == "tool_addition"
			}
			last = block.Get("cache_control")
			if block.Get("type").Str == "tool_addition" && !last.Exists() {
				last = block.Get("tool.definition.cache_control")
			}
			if err := r.checkpoint(last); err != nil {
				return err
			}
		}
	}
	for _, added := range changed {
		active = active || added
	}
	if !active && len(definitions) > 0 {
		return errors.New("at least one tool must not be deferred")
	}
	if choice := body.Get("tool_choice"); choice.Get("type").Str == "tool" || choice.Get("type").Str == "any" {
		if !active {
			return errors.New("tool_choice requires available tools")
		}
		if choice.Get("type").Str == "tool" {
			if _, exists := r.tools[choice.Get("name").Str]; !exists {
				return errors.New("tool_choice requires a declared tool")
			}
			r.requiredTool = choice.Get("name").Str
		} else {
			r.requiredTool = "*"
		}
	}
	if r.citations && (body.Get("output_format").Exists() || body.Get("output_config.format").Exists()) {
		return errors.New("citations cannot be combined with structured outputs")
	}
	automatic := body.Get("cache_control")
	if automatic.Exists() && last.Exists() {
		r.breakpoints--
		if last.Get("ttl").Str != automatic.Get("ttl").Str && (last.Get("ttl").Str == "1h" || automatic.Get("ttl").Str == "1h") {
			return errors.New("conflicting cache checkpoint TTLs")
		}
	}
	return r.checkpoint(automatic)
}

func (r *requestRules) tool(tool ojson.Result) error {
	kind := tool.Get("type").Str
	name := tool.Get("name").Str
	allowed := "type name cache_control defer_loading"
	switch kind {
	case "", "custom":
		allowed += " description input_schema input_examples strict eager_input_streaming"
	case "computer_20250124", "computer_20251124":
		allowed += " display_width_px display_height_px display_number"
		if kind == "computer_20251124" {
			allowed += " enable_zoom"
		}
	case "computer_toolset_20260801", "browser_toolset_20260801":
		allowed = "type configs cache_control"
	case "text_editor_20250728":
		allowed += " max_characters"
	case "code_execution_20250825", "code_execution_20260120":
		allowed += " allowed_callers"
	}
	if err := fields(tool, allowed); err != nil {
		return err
	}
	for _, key := range []string{"strict", "eager_input_streaming", "enable_zoom"} {
		if value := tool.Get(key); value.Exists() && value.Type != ojson.True && value.Type != ojson.False {
			return fmt.Errorf("%s must be a boolean", key)
		}
	}
	for _, key := range []string{"display_number", "max_characters"} {
		if v := tool.Get(key); v.Exists() {
			n, err := strconv.ParseUint(v.Raw, 10, 31)
			if err != nil || n == 0 {
				return fmt.Errorf("invalid %s", key)
			}
		}
	}
	deferred := tool.Get("defer_loading")
	if deferred.Exists() && deferred.Type != ojson.True && deferred.Type != ojson.False {
		return errors.New("defer_loading must be a boolean")
	}
	if deferred.Bool() && (tool.Get("cache_control").Exists() || strings.HasPrefix(kind, "tool_search_tool_")) {
		return errors.New("invalid deferred tool")
	}
	switch kind {
	case "code_execution_20250825", "code_execution_20260120":
		if name != "code_execution" || r.codeExecution {
			return errors.New("expected one tool named code_execution")
		}
		if callers := tool.Get("allowed_callers"); callers.Exists() && (!callers.IsArray() || len(callers.Array()) != 1 || callers.Get("0").Str != "direct") {
			return errors.New("local code execution only supports direct calls")
		}
		r.codeExecution = true
	case "", "custom":
		if name == "" || tool.Get("input_schema.type").Str != "object" {
			return errors.New("custom tools require name and object input_schema")
		}
		if r.request.IsStream(nil) && (tool.Get("eager_input_streaming").Bool() ||
			r.betas[fineToolBeta] && !tool.Get("eager_input_streaming").Exists()) {
			r.fineToolStreaming = true
		}
		if tool.Get("strict").Bool() {
			if len(r.strict) >= 20 {
				return errors.New("at most 20 strict tools are allowed")
			}
			schema, err := r.compileSchema(tool.Get("input_schema"))
			if err != nil {
				return err
			}
			r.strict[name] = schema
		}
	case "tool_search_tool_regex_20251119", "tool_search_tool_bm25_20251119":
		if r.toolSearch {
			return errors.New("invalid tool search selection")
		}
		r.toolSearch = true
		if name != strings.TrimSuffix(kind, "_20251119") {
			return errors.New("invalid search tool name")
		}
	case "computer_20251124", "computer_20250124":
		if r.computer {
			return errors.New("conflicting computer tools")
		}
		r.computer = true
		beta := "computer-use-2025-11-24"
		if kind == "computer_20250124" {
			beta = "computer-use-2025-01-24"
		}
		if !r.betas[beta] || name != "computer" {
			return errors.New("invalid computer tool or missing matching computer-use beta")
		}
		for _, key := range []string{"display_width_px", "display_height_px"} {
			n, err := strconv.ParseUint(tool.Get(key).Raw, 10, 31)
			if err != nil || n == 0 {
				return errors.New("invalid computer display dimensions")
			}
		}
	case "computer_toolset_20260801", "browser_toolset_20260801":
		if r.computer {
			return errors.New("conflicting computer tools")
		}
		r.computer = true
		if configs := tool.Get("configs"); configs.Exists() {
			if !configs.IsObject() {
				return errors.New("invalid toolset configs")
			}
			for _, opts := range configs.Map() {
				if err := fields(opts, "enabled defer_loading"); err != nil {
					return err
				}
				for _, v := range opts.Map() {
					if v.Type != ojson.True && v.Type != ojson.False {
						return errors.New("toolset settings must be boolean")
					}
				}
			}
		}
		if tool.Get("name").Exists() || tool.Get("display_width_px").Exists() || tool.Get("display_height_px").Exists() {
			return errors.New("invalid toolset fields")
		}
	case "bash_20250124", "text_editor_20250728", "text_editor_20250124", "text_editor_20250429", "memory_20250818":
		want, _, _ := strings.Cut(kind, "_")
		if want == "text" {
			want = "str_replace_based_edit_tool"
			if kind == "text_editor_20250124" {
				want = "str_replace_editor"
			}
		}
		if name != want {
			return fmt.Errorf("expected tool name %s", want)
		}
	default:
		return errors.New("unsupported Bedrock tool type")
	}
	return nil
}

func (r *requestRules) block(role string, block ojson.Result) error {
	kind := block.Get("type").Str
	if role == "system" && kind != "text" && kind != "tool_addition" && kind != "tool_removal" {
		return errors.New("invalid system content")
	}
	switch kind {
	case "text":
		if err := fields(block, "type text citations cache_control"); err != nil {
			return err
		}
		if block.Get("text").Type != ojson.String {
			return errors.New("expected text content")
		}
	case "thinking", "redacted_thinking":
		if role != "assistant" || block.Get("cache_control").Exists() {
			return errors.New("invalid thinking block")
		}
		if kind == "thinking" {
			if fields(block, "type thinking signature") != nil || block.Get("thinking").Type != ojson.String {
				return errors.New("invalid thinking block")
			}
			sig := block.Get("signature").Str
			if sig == "" || r.signatures[sig] {
				return errors.New("missing or repeated thinking signature")
			}
			r.signatures[sig] = true
		} else if fields(block, "type data") != nil || block.Get("data").Str == "" {
			return errors.New("invalid redacted thinking")
		}
	case "compaction":
		if fields(block, "type content signature tool_changes cache_control") != nil || block.Get("content").Str == "" {
			return errors.New("invalid compaction block")
		}
		beta := "compact-2026-01-12"
		if block.Get("signature").Exists() {
			if block.Get("signature").Str == "" {
				return errors.New("missing compaction signature")
			}
			beta = "compact-2026-09-04"
		}
		if !r.betas[beta] {
			return errors.New("missing compaction beta")
		}
	case "image", "document":
		if role != "user" {
			return errors.New("media requires a user message")
		}
		src := block.Get("source")
		if err := fields(block, "type source title context citations cache_control"); err != nil {
			return err
		}
		if err := fields(src, "type media_type data"); err != nil {
			return err
		}
		media := src.Get("media_type").Str
		data := src.Get("data").Str
		if kind == "document" {
			doc := document{}
			if citations := block.Get("citations"); citations.Exists() {
				if err := fields(citations, "enabled"); err != nil {
					return err
				}
				enabled := citations.Get("enabled")
				if enabled.Type != ojson.True && enabled.Type != ojson.False {
					return errors.New("expected boolean citations.enabled")
				}
				r.citations = r.citations || enabled.Bool()
				doc.cited = enabled.Bool()
			}
			r.documents = append(r.documents, doc)
			if src.Get("type").Str == "text" && media == "text/plain" && data != "" {
				r.documents[len(r.documents)-1].limit = utf8.RuneCountInString(data)
				return nil
			}
			if media != "application/pdf" {
				return errors.New("expected a PDF or plain text document")
			}
		} else {
			switch media {
			case "image/png", "image/jpeg", "image/webp", "image/gif":
			default:
				return errors.New("invalid image media_type")
			}
		}
		if src.Get("type").Str != "base64" || data == "" {
			return errors.New("expected a base64 media source")
		}
		decoded, err := base64.StdEncoding.DecodeString(data)
		if err != nil || kind == "document" && !bytes.HasPrefix(decoded, []byte("%PDF-")) {
			return errors.New("invalid base64 media or PDF header")
		}
		if kind == "document" {
			if r.deadline.IsZero() {
				r.deadline = time.Now().Add(2 * time.Second)
			}
			if r.readPDF == nil {
				return errors.New("PDF validation unavailable")
			}
			pages, err := r.readPDF(decoded, r.deadline)
			if err != nil {
				return errors.New("invalid, encrypted or oversized PDF")
			}
			doc := &r.documents[len(r.documents)-1]
			doc.pdf, doc.limit = true, pages
		}
	case "tool_addition", "tool_removal":
		if err := fields(block, "type tool cache_control"); err != nil {
			return err
		}
		tool := block.Get("tool")
		if role != "system" || !(r.betas["mid-conversation-tool-changes-2026-07-01"] || r.betas["inline-tools-2026-09-15"]) {
			return errors.New("invalid mid-conversation tool change")
		}
		if tool.Get("type").Str == "tool_definition" && kind == "tool_addition" && r.betas["inline-tools-2026-09-15"] {
			definition := tool.Get("definition")
			if block.Get("cache_control").Exists() && (definition.Get("cache_control").Exists() || definition.Get("defer_loading").Bool()) {
				return errors.New("invalid tool addition cache checkpoint")
			}
			if err := r.tool(definition); err != nil {
				return err
			}
			name := definition.Get("name").Str
			if _, exists := r.tools[name]; exists || name == "" {
				return errors.New("invalid inline tool name")
			}
			r.tools[name] = definition.Get("defer_loading").Bool()
			return nil
		}
		deferred, exists := r.tools[tool.Get("name").Str]
		if tool.Get("type").Str != "tool_reference" || !exists {
			return errors.New("expected a reference to a declared tool")
		}
		if deferred && block.Get("cache_control").Exists() {
			return errors.New("cannot cache a deferred tool")
		}
	case "tool_use", "server_tool_use":
		if err := fields(block, "type id name input cache_control toolset_name caller"); err != nil {
			return err
		}
		if role != "assistant" || block.Get("id").Str == "" || block.Get("name").Str == "" || !block.Get("input").IsObject() {
			return errors.New("invalid tool use")
		}
	case "bash_code_execution_tool_result":
		if !r.codeExecution || role != "assistant" || block.Get("tool_use_id").Str == "" || fields(block, "type tool_use_id content cache_control") != nil {
			return errors.New("invalid code execution result")
		}
		switch block.Get("content.type").Str {
		case "bash_code_execution_result", "bash_code_execution_tool_result_error":
		default:
			return errors.New("invalid code execution result type")
		}
	case "tool_result", "tool_search_tool_result":
		if err := fields(block, "type tool_use_id content is_error cache_control toolset_name"); err != nil {
			return err
		}
		if role == "user" && kind == "tool_search_tool_result" || role == "assistant" && kind == "tool_result" {
			return errors.New("invalid tool result role")
		}
		if content := block.Get("content"); content.IsArray() {
			for _, item := range content.Array() {
				switch item.Get("type").Str {
				case "tool_reference":
					if _, ok := r.tools[item.Get("tool_name").Str]; !ok {
						return errors.New("unknown tool reference")
					}
				case "text", "image", "document":
					if err := r.block("user", item); err != nil {
						return err
					}
				default:
					return errors.New("invalid tool result content")
				}
			}
		}
		if block.Get("tool_use_id").Str == "" {
			return errors.New("missing tool_use_id")
		}
	default:
		return errors.New("unsupported content block")
	}
	return nil
}
