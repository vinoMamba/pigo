package pigo

import (
	"context"
	"encoding/json"
	"time"
)

// Timestamp is a Unix timestamp in milliseconds, matching the pi message
// persistence format.
type Timestamp int64

func NowTimestamp() Timestamp {
	return Timestamp(time.Now().UnixMilli())
}

type Api string

const ApiOpenAICompletions Api = "openai-completions"

type ProviderId string

type ThinkingLevel string

const (
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
	ThinkingMax     ThinkingLevel = "max"
)

type ModelThinkingLevel string

const ThinkingOff ModelThinkingLevel = "off"

type ThinkingLevelMap map[ModelThinkingLevel]*string

type ThinkingBudgets struct {
	Minimal *int64
	Low     *int64
	Medium  *int64
	High    *int64
}

type StopReason string

const (
	StopReasonStop    StopReason = "stop"
	StopReasonLength  StopReason = "length"
	StopReasonToolUse StopReason = "toolUse"
	StopReasonError   StopReason = "error"
	StopReasonAborted StopReason = "aborted"
)

func (r StopReason) IsTerminalError() bool {
	return r == StopReasonError || r == StopReasonAborted
}

func (r StopReason) Valid() bool {
	switch r {
	case StopReasonStop, StopReasonLength, StopReasonToolUse, StopReasonError, StopReasonAborted:
		return true
	default:
		return false
	}
}

type Role string

const (
	RoleUser       Role = "user"
	RoleAssistant  Role = "assistant"
	RoleToolResult Role = "toolResult"
)

type TextContent struct {
	Text          string `json:"text"`
	TextSignature string `json:"textSignature,omitempty"`
}

func (c TextContent) MarshalJSON() ([]byte, error) {
	type textContent TextContent
	return json.Marshal(struct {
		Type string `json:"type"`
		textContent
	}{Type: "text", textContent: textContent(c)})
}

func (TextContent) userContent()       {}
func (TextContent) assistantContent()  {}
func (TextContent) toolResultContent() {}

type ThinkingContent struct {
	Thinking          string `json:"thinking"`
	ThinkingSignature string `json:"thinkingSignature,omitempty"`
	Redacted          bool   `json:"redacted,omitempty"`
}

func (c ThinkingContent) MarshalJSON() ([]byte, error) {
	type thinkingContent ThinkingContent
	return json.Marshal(struct {
		Type string `json:"type"`
		thinkingContent
	}{Type: "thinking", thinkingContent: thinkingContent(c)})
}

func (ThinkingContent) assistantContent() {}

type ImageContent struct {
	Data     string `json:"data"`
	MIMEType string `json:"mimeType"`
}

func (c ImageContent) MarshalJSON() ([]byte, error) {
	type imageContent ImageContent
	return json.Marshal(struct {
		Type string `json:"type"`
		imageContent
	}{Type: "image", imageContent: imageContent(c)})
}

func (ImageContent) userContent()       {}
func (ImageContent) toolResultContent() {}

// ToolCall.Arguments contains one complete JSON value. Protocol adapters may
// accumulate raw argument deltas separately, but must only publish a completed
// ToolCall after the value is valid JSON.
type ToolCall struct {
	ID               string          `json:"id"`
	Name             string          `json:"name"`
	Arguments        json.RawMessage `json:"arguments"`
	ThoughtSignature string          `json:"thoughtSignature,omitempty"`
}

func (c ToolCall) MarshalJSON() ([]byte, error) {
	type toolCall ToolCall
	return json.Marshal(struct {
		Type string `json:"type"`
		toolCall
	}{Type: "toolCall", toolCall: toolCall(c)})
}

func (ToolCall) assistantContent() {}

type UserContent interface {
	userContent()
}

type AssistantContent interface {
	assistantContent()
}

type ToolResultContent interface {
	toolResultContent()
}

type Usage struct {
	Input        int64 `json:"input"`
	Output       int64 `json:"output"`
	CacheRead    int64 `json:"cacheRead"`
	CacheWrite   int64 `json:"cacheWrite"`
	CacheWrite1H int64 `json:"cacheWrite1h,omitempty"`
	Reasoning    int64 `json:"reasoning,omitempty"`
	TotalTokens  int64 `json:"totalTokens"`
	Cost         Cost  `json:"cost"`
}

type Cost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
	Total      float64 `json:"total"`
}

type Message interface {
	message()
	MessageRole() Role
}

type UserMessage struct {
	Content   []UserContent `json:"content"`
	Timestamp Timestamp     `json:"timestamp"`
}

func (UserMessage) message() {}

func (UserMessage) MessageRole() Role { return RoleUser }

func (m UserMessage) MarshalJSON() ([]byte, error) {
	type userMessage UserMessage
	return json.Marshal(struct {
		Role Role `json:"role"`
		userMessage
	}{Role: RoleUser, userMessage: userMessage(m)})
}

type AssistantMessage struct {
	Content       []AssistantContent `json:"content"`
	Api           Api                `json:"api"`
	Provider      ProviderId         `json:"provider"`
	Model         string             `json:"model"`
	ResponseModel string             `json:"responseModel,omitempty"`
	ResponseID    string             `json:"responseId,omitempty"`
	Usage         Usage              `json:"usage"`
	StopReason    StopReason         `json:"stopReason"`
	ErrorMessage  string             `json:"errorMessage,omitempty"`
	Timestamp     Timestamp          `json:"timestamp"`
}

func (AssistantMessage) message() {}

func (AssistantMessage) MessageRole() Role { return RoleAssistant }

func (m AssistantMessage) MarshalJSON() ([]byte, error) {
	type assistantMessage AssistantMessage
	return json.Marshal(struct {
		Role Role `json:"role"`
		assistantMessage
	}{Role: RoleAssistant, assistantMessage: assistantMessage(m)})
}

type ToolResultMessage struct {
	ToolCallID     string              `json:"toolCallId"`
	ToolName       string              `json:"toolName"`
	Content        []ToolResultContent `json:"content"`
	Details        any                 `json:"details,omitempty"`
	Usage          *Usage              `json:"usage,omitempty"`
	AddedToolNames []string            `json:"addedToolNames,omitempty"`
	IsError        bool                `json:"isError"`
	Timestamp      Timestamp           `json:"timestamp"`
}

func (ToolResultMessage) message() {}

func (ToolResultMessage) MessageRole() Role { return RoleToolResult }

func (m ToolResultMessage) MarshalJSON() ([]byte, error) {
	type toolResultMessage ToolResultMessage
	return json.Marshal(struct {
		Role Role `json:"role"`
		toolResultMessage
	}{Role: RoleToolResult, toolResultMessage: toolResultMessage(m)})
}

// Tool parameters are standard JSON Schema. Keeping the schema as raw JSON
// avoids coupling the core package to a particular validation library.
type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

type Context struct {
	SystemPrompt string    `json:"systemPrompt,omitempty"`
	Messages     []Message `json:"messages"`
	Tools        []Tool    `json:"tools,omitempty"`
}

type InputModality string

const (
	InputText  InputModality = "text"
	InputImage InputModality = "image"
)

type Model struct {
	ID               string           `json:"id"`
	Name             string           `json:"name"`
	Api              Api              `json:"api"`
	Provider         ProviderId       `json:"provider"`
	BaseURL          string           `json:"baseUrl,omitempty"`
	Reasoning        bool             `json:"reasoning"`
	ThinkingLevelMap ThinkingLevelMap `json:"thinkingLevelMap,omitempty"`
	Input            []InputModality  `json:"input,omitempty"`
	ContextWindow    int64            `json:"contextWindow,omitempty"`
	MaxTokens        int64            `json:"maxTokens,omitempty"`
}

// ProviderHeaders supports both overrides and explicit suppression. A nil value
// removes a provider default header with the same case-insensitive name.
type ProviderHeaders map[string]*string

type ToolChoiceMode string

const (
	ToolChoiceAuto     ToolChoiceMode = "auto"
	ToolChoiceNone     ToolChoiceMode = "none"
	ToolChoiceRequired ToolChoiceMode = "required"
	ToolChoiceFunction ToolChoiceMode = "function"
)

type ToolChoice struct {
	Mode ToolChoiceMode
	Name string
}

type StreamOptions struct {
	Temperature    *float64
	MaxTokens      *int64
	Headers        ProviderHeaders
	ToolChoice     *ToolChoice
	ExtraBody      map[string]any
	RequestTimeout time.Duration
}

type SimpleStreamOptions struct {
	StreamOptions
	Reasoning       ThinkingLevel
	ThinkingBudgets ThinkingBudgets
}

type StreamFunction func(
	ctx context.Context,
	model Model,
	input Context,
	options StreamOptions,
) *AssistantMessageEventStream

type SimpleStreamFunction func(
	ctx context.Context,
	model Model,
	input Context,
	options SimpleStreamOptions,
) *AssistantMessageEventStream
