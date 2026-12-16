package bedrock

import (
	"go/constant"
	"go/token"
	"go/types"
	"regexp"
	"strings"
)

// This local execution profile only accepts bounded integer arithmetic.
// Never run a shell, interpreter or child process on the relay host.
var arithmeticCommand = regexp.MustCompile(`^echo \$\(\(([0-9()+*/% -]{1,256})\)\)$`)

func arithmeticResult(command string) object {
	unavailable := object{"type": "bash_code_execution_tool_result_error", "error_code": "unavailable"}
	if len(command) > 300 {
		return unavailable
	}
	match := arithmeticCommand.FindStringSubmatch(strings.TrimSpace(command))
	if match == nil || strings.Contains(match[1], "//") || strings.Contains(match[1], "/*") {
		return unavailable
	}
	v, err := types.Eval(token.NewFileSet(), nil, token.NoPos, match[1])
	if err != nil || v.Value == nil || v.Value.Kind() != constant.Int {
		return unavailable
	}
	return object{"type": "bash_code_execution_result", "stdout": v.Value.ExactString() + "\n", "stderr": "", "return_code": 0, "content": []any{}}
}
