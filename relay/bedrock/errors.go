package bedrock

import (
	"fmt"
	"net/http"

	"github.com/QuantumNous/new-api/common"
	"github.com/QuantumNous/new-api/relaykit/types"
	"github.com/gin-gonic/gin"
)

// Bedrock error types placed on the Anthropic error envelope. The HTTP status
// stays the one the client SDK already retries on; only the type name and the
// x-amzn-ErrorType header follow AWS Bedrock.
const (
	ErrorTypeValidation            = "ValidationException"
	ErrorTypeThrottling            = "ThrottlingException"
	ErrorTypeAccessDenied          = "AccessDeniedException"
	ErrorTypeModelTimeout          = "ModelTimeoutException"
	ErrorTypeOverloaded            = "overloaded_error"
	ErrorTypeServiceUnavailable    = "ServiceUnavailableException"
	ErrorTypeInternal              = "InternalServerException"
	ErrorTypeUnrecognizedClient    = "UnrecognizedClientException"
	ErrorTypeResourceNotFound      = "ResourceNotFoundException"
	ErrorTypeRequestEntityTooLarge = "RequestEntityTooLargeException"
)

var bedrockErrorTypes = map[string]bool{
	ErrorTypeValidation:            true,
	ErrorTypeThrottling:            true,
	ErrorTypeAccessDenied:          true,
	ErrorTypeModelTimeout:          true,
	ErrorTypeOverloaded:            true,
	ErrorTypeServiceUnavailable:    true,
	ErrorTypeInternal:              true,
	ErrorTypeUnrecognizedClient:    true,
	ErrorTypeResourceNotFound:      true,
	ErrorTypeRequestEntityTooLarge: true,
}

// IsBedrockErrorType reports whether name is one of the Bedrock error types.
func IsBedrockErrorType(name string) bool {
	return bedrockErrorTypes[name]
}

// ErrorTypeForStatus maps an HTTP status to the Bedrock error type.
func ErrorTypeForStatus(status int) string {
	switch status {
	case http.StatusRequestEntityTooLarge:
		return ErrorTypeRequestEntityTooLarge
	case http.StatusBadRequest, http.StatusUnprocessableEntity, http.StatusConflict:
		return ErrorTypeValidation
	case http.StatusUnauthorized:
		return ErrorTypeUnrecognizedClient
	case http.StatusForbidden:
		return ErrorTypeAccessDenied
	case http.StatusNotFound:
		return ErrorTypeResourceNotFound
	case http.StatusRequestTimeout, http.StatusGatewayTimeout:
		return ErrorTypeModelTimeout
	case http.StatusTooManyRequests:
		return ErrorTypeThrottling
	case 529:
		return ErrorTypeOverloaded
	case http.StatusBadGateway, http.StatusServiceUnavailable:
		return ErrorTypeServiceUnavailable
	}
	if status >= 500 {
		return ErrorTypeInternal
	}
	return ErrorTypeValidation
}

// errorRequestID returns the request ID the response will carry. The request
// ID middleware sets RequestIdKey in the context and as the X-Oneapi-Request-Id
// response header; when a handler is reached without that middleware (tests,
// direct calls), generate one and record it in both places so x-amzn-requestid
// always equals the response request-id header.
func errorRequestID(c *gin.Context) string {
	if c == nil {
		return ""
	}
	if id := common.GetContextKeyString(c, common.RequestIdKey); id != "" {
		if c.Writer != nil && c.Writer.Header().Get(common.RequestIdKey) == "" {
			c.Header(common.RequestIdKey, id)
		}
		return id
	}
	if c.Writer != nil {
		if id := c.Writer.Header().Get(common.RequestIdKey); id != "" {
			common.SetContextKey(c, common.RequestIdKey, id)
			return id
		}
	}
	id := common.NewRequestId()
	common.SetContextKey(c, common.RequestIdKey, id)
	c.Header(common.RequestIdKey, id)
	return id
}

// ApplyErrorProfile rewrites an error into the Bedrock dialect while keeping
// the Anthropic error envelope: the type is replaced with the Bedrock name and
// the x-amzn-ErrorType / x-amzn-requestid headers are recorded. The original
// status code, message and skip-retry flag are preserved. Already-mapped
// errors are returned unchanged.
func ApplyErrorProfile(c *gin.Context, apiErr *types.NewAPIError) *types.NewAPIError {
	if apiErr == nil {
		return nil
	}
	status := apiErr.StatusCode
	if status == 0 {
		status = http.StatusInternalServerError
	}
	var (
		currentType string
		message     string
	)
	switch relayErr := apiErr.RelayError.(type) {
	case types.ClaudeError:
		currentType, message = relayErr.Type, relayErr.Message
	case types.OpenAIError:
		currentType, message = fmt.Sprint(relayErr.Code), relayErr.Message
	}
	if message == "" {
		message = apiErr.Error()
	}
	bedrockType := ErrorTypeForStatus(status)
	if IsBedrockErrorType(currentType) {
		bedrockType = currentType
	}
	if c != nil {
		c.Header("x-amzn-ErrorType", bedrockType)
		if id := errorRequestID(c); id != "" {
			c.Header("x-amzn-requestid", id)
		}
	}
	if claudeErr, ok := apiErr.RelayError.(types.ClaudeError); ok && claudeErr.Type == bedrockType {
		return apiErr
	}
	opts := make([]types.NewAPIErrorOptions, 0, 1)
	if types.IsSkipRetryError(apiErr) {
		opts = append(opts, types.ErrOptionWithSkipRetry())
	}
	return types.WithClaudeError(types.ClaudeError{Type: bedrockType, Message: message}, status, opts...)
}

// NewValidationError returns a 400 ValidationException in the Bedrock dialect.
func NewValidationError(c *gin.Context, err error) *types.NewAPIError {
	message := ""
	if err != nil {
		message = err.Error()
	}
	apiErr := types.WithClaudeError(types.ClaudeError{Type: ErrorTypeValidation, Message: message}, http.StatusBadRequest, types.ErrOptionWithSkipRetry())
	return ApplyErrorProfile(c, apiErr)
}
