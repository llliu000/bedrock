package bedrock

import (
	"errors"
	"fmt"
	"maps"
	"regexp"
	"slices"
	"strings"

	"github.com/QuantumNous/new-api/common"
)

func (l *localRequest) declare(tool object) error {
	name, _ := tool["name"].(string)
	kind, _ := tool["type"].(string)
	switch kind {
	case "computer_toolset_20260801", "browser_toolset_20260801":
		configs, _ := tool["configs"].(object)
		members := []string{"cursor_position", "double_click", "hold_key", "key", "left_click", "left_click_drag",
			"left_mouse_down", "left_mouse_up", "middle_click", "mouse_move", "right_click", "screenshot",
			"scroll", "triple_click", "type", "wait", "zoom"}
		if kind == "browser_toolset_20260801" {
			members = []string{"navigate", "click", "type", "scroll", "screenshot", "go_back", "go_forward"}
		}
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

// Resolve an explicitly named deferred tool before inference. Only search
// names in this request and expose only the matching definitions.
func (l *localRequest) discoverNamedTool(text string, choice any) error {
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
	for _, name := range words {
		if l.definitions[name]["defer_loading"] != true || l.loaded[name] || l.removed[name] {
			continue
		}
		query := name
		if l.search == "tool_search_tool_regex" {
			query = "^" + regexp.QuoteMeta(name) + "$"
		}
		input := object{"query": query}
		id := "srvtoolu_" + common.GetUUID()
		result, err := l.searchResult(id, input)
		if err != nil {
			return err
		}
		refs := result["content"].(object)["tool_references"].([]object)
		if len(refs) == 0 {
			continue
		}
		for _, ref := range refs {
			l.loaded[ref["tool_name"].(string)] = true
		}
		l.discovery = []any{object{"type": "server_tool_use", "id": id, "name": l.search, "input": input}, result}
		break
	}
	return nil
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
			tool = object{"name": name, "description": "Search deferred tools by query. Use a regular expression for regex search.", "input_schema": object{"type": "object", "properties": object{"query": object{"type": "string"}}, "required": []string{"query"}}}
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
	fmt.Fprintf(system, "\nAvailable client tools: %s\nTo request a tool, return only a JSON object of the form {\"call\":%q,\"name\":\"tool name\",\"input\":{}}. Use only listed tools. Do not execute tools.", definitions, l.nonce)
	if l.forced != "" {
		system.WriteString(" You must request one tool.")
	}
	return nil
}

// Tool search is local and restricted to the request's deferred definitions.
// A pause_turn lets the client continue with the matching tool references
// without an extra unmetered upstream inference.
func (l *localRequest) searchResult(id string, input object) (object, error) {
	query, _ := input["query"].(string)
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
		name  string
		score int
	}
	var matches []match
	for name, tool := range l.definitions {
		if tool["defer_loading"] != true || l.removed[name] || l.loaded[name] {
			continue
		}
		data, err := common.Marshal([]any{name, tool["description"], tool["input_schema"]})
		if err != nil {
			return nil, err
		}
		score := 0
		if pattern != nil {
			if pattern.MatchString(name) || pattern.Match(data) {
				score = 1
			}
		} else {
			doc := strings.ToLower(string(data))
			for word := range strings.FieldsSeq(strings.ToLower(query)) {
				score += strings.Count(doc, word)
			}
		}
		if score > 0 {
			matches = append(matches, match{name, score})
		}
	}
	slices.SortFunc(matches, func(a, b match) int {
		if a.score == b.score {
			return strings.Compare(a.name, b.name)
		}
		return b.score - a.score
	})
	refs := make([]object, 0, 5)
	for _, m := range matches[:min(5, len(matches))] {
		refs = append(refs, object{"type": "tool_reference", "tool_name": m.name})
	}
	return object{"type": "tool_search_tool_result", "tool_use_id": id, "content": object{"type": "tool_search_tool_search_result", "tool_references": refs}}, nil
}
