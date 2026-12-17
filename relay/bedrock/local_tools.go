package bedrock

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/MoeForge/moego/ojson"
	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/dto"
)

func toolsetMembers(kind string) []string {
	switch kind {
	case "computer_toolset_20260801":
		return []string{"cursor_position", "double_click", "hold_key", "key", "left_click", "left_click_drag", "left_mouse_down", "left_mouse_up", "middle_click", "mouse_move", "right_click", "screenshot", "scroll", "triple_click", "type", "wait", "zoom"}
	case "browser_toolset_20260801":
		return []string{"navigate", "click", "type", "scroll", "screenshot", "go_back", "go_forward"}
	default:
		return nil
	}
}

func (l *localRequest) declare(tool object) error {
	name, _ := tool["name"].(string)
	kind, _ := tool["type"].(string)
	switch kind {
	case "computer_toolset_20260801", "browser_toolset_20260801":
		configs, _ := tool["configs"].(object)
		members := toolsetMembers(kind)
		for name := range configs {
			if !slices.Contains(members, name) {
				return errors.New("unknown toolset member")
			}
		}
		enabled := 0
		deferred := false
		for _, member := range members {
			opts, _ := configs[member].(object)
			if opts["enabled"] == false {
				continue
			}
			if l.definitions[member] != nil {
				return errors.New("duplicate toolset member")
			}
			if enabled > 0 && deferred != (opts["defer_loading"] == true) {
				return errors.New("enabled toolset members must share defer_loading")
			}
			enabled++
			deferred = opts["defer_loading"] == true
			l.definitions[member] = object{"name": member, "toolset_name": strings.Split(kind, "_")[0], "defer_loading": opts["defer_loading"] == true}
		}
		return nil
	case "tool_search_tool_regex_20251119", "tool_search_tool_bm25_20251119":
		l.search = name
	}
	if name == "" || l.definitions[name] != nil {
		return errors.New("invalid local tool definition")
	}
	delete(tool, "cache_control")
	l.definitions[name] = tool
	return nil
}

func (l *localRequest) change(block object) error {
	tool, _ := block["tool"].(object)
	name, _ := tool["name"].(string)
	if definition, ok := tool["definition"].(object); ok {
		if err := l.declare(definition); err != nil {
			return err
		}
		name, _ = definition["name"].(string)
	}
	if l.definitions[name] == nil {
		return errors.New("tool change references unknown definition")
	}
	l.removed[name] = block["type"] == "tool_removal"
	if tool["type"] == "tool_reference" {
		l.loaded[name] = !l.removed[name]
	}
	delete(block, "cache_control")
	l.changes = append(l.changes, block)
	return nil
}

func (l *localRequest) available(name string) bool {
	tool := l.definitions[name]
	return tool != nil && !l.removed[name] && (tool["defer_loading"] != true || l.loaded[name])
}

// Search only the client's deferred definitions. A question need not
// mention the exact name of the tool that can answer it.
func (l *localRequest) discoverTools(text string, choice any) error {
	options, _ := choice.(object)
	if !l.available(l.search) || options["type"] == "none" {
		return nil
	}
	words := strings.FieldsFunc(text, func(c rune) bool {
		return !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-')
	})
	if options["type"] == "tool" {
		name, _ := options["name"].(string)
		words = []string{name}
	}
	var query string
	for _, name := range words {
		if l.definitions[name]["defer_loading"] != true || l.loaded[name] || l.removed[name] {
			continue
		}
		query = name
		if l.search == "tool_search_tool_regex" {
			query = "^" + regexp.QuoteMeta(name) + "$"
		}
		break
	}
	if query == "" {
		if options["type"] == "tool" {
			return nil
		}
		terms := searchTerms(text)
		if len(terms) == 0 {
			return nil
		}
		query = strings.Join(terms, " ")
		if l.search == "tool_search_tool_regex" {
			query = "(?i)(" + strings.Join(terms, "|") + ")"
		}
	}
	input := object{"query": query}
	if l.search == "tool_search_tool_regex" {
		input = object{"pattern": query}
	}
	id := "srvtoolu_" + common.GetUUID()
	result, err := l.searchResult(id, input)
	if err != nil {
		return err
	}
	refs := result["content"].(object)["tool_references"].([]object)
	if len(refs) == 0 {
		return nil
	}
	for _, ref := range refs {
		l.loaded[ref["tool_name"].(string)] = true
	}
	l.discovery = []any{object{"type": "server_tool_use", "id": id, "name": l.search, "input": input}, result}
	return nil
}

var searchWord = regexp.MustCompile(`[\p{L}\p{N}]+`)

func searchTerms(text string) []string {
	var terms []string
	size := 0
	for _, word := range searchWord.FindAllString(strings.ToLower(text), 128) {
		switch word {
		case "the", "and", "for", "what", "which", "with", "can", "you", "from", "this", "that", "find", "tell", "use", "using", "tool", "tools", "search", "please", "answer", "only", "call", "get":
			continue
		}
		if len(word) < 3 || len(word) > 80 || slices.Contains(terms, word) {
			continue
		}
		size += len(word) + 1
		if size > 480 || len(terms) >= 32 {
			break
		}
		terms = append(terms, word)
	}
	return terms
}

func (l *localRequest) toolInstructions(system *strings.Builder, choice any) error {
	options, _ := choice.(object)
	if options["type"] == "none" || len(l.definitions) == 0 {
		return nil
	}
	if options["type"] == "tool" {
		l.forced, _ = options["name"].(string)
		if !l.available(l.forced) {
			return errors.New("tool_choice references an unavailable tool")
		}
	} else if options["type"] == "any" {
		l.forced = "*"
	}
	var tools []object
	for _, name := range slices.Sorted(maps.Keys(l.definitions)) {
		if !l.available(name) || l.forced != "" && l.forced != "*" && l.forced != name {
			continue
		}
		tool := l.definitions[name]
		if name == "code_execution" && (tool["type"] == "code_execution_20250825" || tool["type"] == "code_execution_20260120") {
			tool = object{"name": name, "description": "Bounded integer calculator. Request command echo $((expression)) using only integers, parentheses and + - * / %. No other commands are available.", "input_schema": object{"type": "object", "properties": object{"command": object{"type": "string"}}, "required": []string{"command"}}}
		}
		if name == l.search {
			if len(l.discovery) > 0 && l.forced != l.search {
				continue
			}
			key := "query"
			if name == "tool_search_tool_regex" {
				key = "pattern"
			}
			tool = object{"name": name, "description": "Search deferred tools by keyword or regex pattern.", "input_schema": object{"type": "object", "properties": object{key: object{"type": "string"}}, "required": []string{key}}}
		}
		tools = append(tools, tool)
	}
	if len(tools) == 0 {
		if l.forced != "" {
			return errors.New("tool_choice requires an available tool")
		}
		return nil
	}
	definitions, err := common.Marshal(tools)
	if err != nil {
		return err
	}
	l.nonce = common.GetUUID()
	l.offered = tools
	l.promptEnd = system.Len()
	fmt.Fprintf(system, "\nAvailable client tools: %s\nTo request a tool, return only a JSON object of the form {\"call\":%q,\"name\":\"tool name\",\"input\":{}}. Use only listed tools. Do not execute tools.", definitions, l.nonce)
	if l.forced != "" {
		system.WriteString(" You must request one tool.")
	}
	return nil
}

func (r *Response) FineToolStreaming() bool {
	return r.stream && r.rules != nil && r.rules.fineToolStreaming
}

func (r *Response) ComputerTools() bool {
	return r.rules != nil && r.rules.computer
}

func (r *Response) CanRecoverTool() bool {
	return (r.ComputerTools() || r.FineToolStreaming()) && r.rules.requiredTool != "" &&
		!r.SafeguardsRequested() && !r.rules.toolSearch && !r.rules.codeExecution
}

func (r *Response) ShouldHoldToolStart() bool {
	return r.CanRecoverTool() || r.rules != nil && r.rules.guardedToolTurn
}

func (r *Response) EmptyGuardedTurn() bool {
	return r.SafeguardsRequested() && r.next == 0 && (r.err == errMissingTool || r.err == errEmptyGuardedTurn)
}

// Only a nested gateway's explicit missing-call event is recoverable. The
// initial message must still be held and no local block may have started.
func (r *Response) ObserveToolStreamError(message string) bool {
	if !r.FineToolStreaming() || !r.CanRecoverTool() || r.pendingStart == "" || r.err != nil || r.next != 0 || r.stopping ||
		r.collect != nil && (r.collect.source.next != 0 || r.collect.source.stopping) {
		return false
	}
	reason, suffix, hasID := strings.Cut(message, " (request id: ")
	if reason != errMissingTool.Error() {
		return false
	}
	if hasID {
		id, ok := strings.CutSuffix(suffix, ")")
		if !ok || id == "" || strings.ContainsAny(id, "() \t\r\n") {
			return false
		}
	}
	r.err = errMissingTool
	r.retryStandardTools = r.local == nil
	return true
}

func (r *Response) MissingRequiredTool() bool {
	return r.CanRecoverTool() && r.next == 0 && (r.err == errMissingTool || r.err == errEmptyMessage)
}

// Apply the legacy beta default on the native attempt only. Keep each
// schema's original key order and any explicit per-tool opt-out.
func (r *Response) ApplyToolStreaming(req *dto.ClaudeRequest) error {
	if !r.FineToolStreaming() || !r.rules.betas[fineToolBeta] {
		return nil
	}
	raw, err := common.Marshal(req.Tools)
	if err != nil {
		return err
	}
	tools := ojson.NewDoc(raw)
	for i, def := range ojson.ParseBytes(raw).Array() {
		kind := def.Get("type").Str
		if (kind != "" && kind != "custom") || def.Get("eager_input_streaming").Exists() {
			continue
		}
		if err := tools.Set(strconv.Itoa(i)+".eager_input_streaming", true); err != nil {
			return err
		}
	}
	req.Tools = common.RawMessage(tools.Bytes())
	return nil
}

// ClientTools renders resolved definitions as ordinary Messages tools.
// Hidden definitions and provider-specific toolset fields stay at the gateway.
func (r *Response) ClientTools(req *dto.ClaudeRequest) *dto.ClaudeRequest {
	l := r.local
	if l == nil || len(l.offered) == 0 || (!r.rules.computer && !r.rules.toolSearch && !r.FineToolStreaming()) {
		return nil
	}
	tools := make([]any, 0, len(l.offered))
	for _, tool := range l.offered {
		name, _ := tool["name"].(string)
		schema := tool["input_schema"]
		if schema == nil {
			schema = object{"type": "object", "properties": object{}}
		}
		ordinary := object{"name": name, "input_schema": schema}
		if description, ok := tool["description"].(string); ok {
			ordinary["description"] = description
		} else if set, ok := tool["toolset_name"].(string); ok {
			ordinary["description"] = set + " tool: " + strings.ReplaceAll(name, "_", " ")
			if name == "screenshot" {
				ordinary["description"] = "Capture the current screen. Takes no arguments."
			}
		}
		tools = append(tools, ordinary)
	}
	attempt := *req
	attempt.Tools = tools
	attempt.ToolChoice = r.rules.request.ToolChoice
	attempt.System = nil
	if l.promptEnd > 0 {
		attempt.System = req.GetStringSystem()[:l.promptEnd]
	}
	return &attempt
}

// Tool search is local and restricted to the request's deferred definitions.
// A pause_turn lets the client continue with the matching tool references
// without an extra unmetered upstream inference.
func (l *localRequest) searchResult(id string, input object) (object, error) {
	query, _ := input["query"].(string)
	if pattern, ok := input["pattern"].(string); ok && l.search == "tool_search_tool_regex" {
		query = pattern
	}
	if query == "" || len(query) > 512 {
		return nil, errors.New("invalid tool search query")
	}
	var pattern *regexp.Regexp
	if l.search == "tool_search_tool_regex" {
		var err error
		pattern, err = regexp.Compile(query)
		if err != nil {
			return nil, errors.New("invalid tool search expression")
		}
	}
	type match struct {
		name      string
		length    int
		frequency map[string]int
		score     float64
	}
	var matches []match
	terms := searchTerms(query)
	df := make(map[string]int)
	tokenCount, documents := 0, 0
	for name, tool := range l.definitions {
		if tool["defer_loading"] != true || l.removed[name] || l.loaded[name] {
			continue
		}
		data, err := common.Marshal([]any{name, tool["description"], tool["input_schema"]})
		if err != nil {
			return nil, err
		}
		documents++
		m := match{name: name, frequency: make(map[string]int)}
		if pattern != nil {
			if !pattern.MatchString(name) && !pattern.Match(data) {
				continue
			}
			m.score = 1
		}
		if strings.EqualFold(name, query) {
			m.score += 1000
		}
		for _, word := range searchWord.FindAllString(strings.ToLower(string(data)), -1) {
			m.length++
			if !slices.Contains(terms, word) {
				continue
			}
			if m.frequency[word] == 0 {
				df[word]++
			}
			m.frequency[word]++
		}
		tokenCount += m.length
		if m.score > 0 || len(m.frequency) > 0 {
			matches = append(matches, m)
		}
	}
	// BM25 also ranks broad regex matches by their relevant query terms.
	for i := range matches {
		m := &matches[i]
		lengthRatio := float64(m.length) * float64(documents) / float64(max(1, tokenCount))
		for _, word := range terms {
			f := float64(m.frequency[word])
			idf := math.Log1p((float64(documents-df[word]) + 0.5) / (float64(df[word]) + 0.5))
			m.score += idf * f * 2.2 / (f + 1.2*(0.25+0.75*lengthRatio))
		}
	}
	slices.SortFunc(matches, func(a, b match) int {
		if a.score == b.score {
			return strings.Compare(a.name, b.name)
		}
		if a.score > b.score {
			return -1
		}
		return 1
	})
	refs := make([]object, 0, 5)
	for _, m := range matches[:min(5, len(matches))] {
		refs = append(refs, object{"type": "tool_reference", "tool_name": m.name})
	}
	return object{"type": "tool_search_tool_result", "tool_use_id": id, "content": object{"type": "tool_search_tool_search_result", "tool_references": refs}}, nil
}
