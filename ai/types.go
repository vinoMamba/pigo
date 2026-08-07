package ai

import "encoding/json"

// API identifies a wire protocol (openai-completions, anthropic-messages, …).
type API string

const (
	// APIOpenAICompletions is the Chat Completions streaming protocol.
	APIOpenAICompletions API = "openai-completions"
)

// ProviderID identifies a model vendor or gateway.
type ProviderID string

const (
	ProviderOpenAI   ProviderID = "openai"
	ProviderDeepSeek ProviderID = "deepseek"
)

// ThinkingLevel is the requested reasoning effort.
type ThinkingLevel string

const (
	ThinkingOff     ThinkingLevel = "off"
	ThinkingMinimal ThinkingLevel = "minimal"
	ThinkingLow     ThinkingLevel = "low"
	ThinkingMedium  ThinkingLevel = "medium"
	ThinkingHigh    ThinkingLevel = "high"
	ThinkingXHigh   ThinkingLevel = "xhigh"
	ThinkingMax     ThinkingLevel = "max"
)

// StopReason explains why an assistant turn ended.
type StopReason string

const (
	StopPending  StopReason = "pending"
	StopNormal   StopReason = "stop"
	StopLength   StopReason = "length"
	StopToolUse  StopReason = "toolUse"
	StopError    StopReason = "error"
	StopAborted  StopReason = "aborted"
	StopDeferred StopReason = "deferred"
)

// CostRates is per-million-token pricing for a model.
type CostRates struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
}

// Cost is the computed dollar cost for one request.
type Cost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
	Total      float64 `json:"total"`
}

// Usage is token accounting for a model call.
type Usage struct {
	Input       int  `json:"input"`
	Output      int  `json:"output"`
	CacheRead   int  `json:"cacheRead"`
	CacheWrite  int  `json:"cacheWrite"`
	Reasoning   *int `json:"reasoning,omitempty"`
	TotalTokens int  `json:"totalTokens"`
	Cost        Cost `json:"cost"`
}

// Model describes a callable LLM endpoint.
type Model struct {
	ID            string     `json:"id"`
	Name          string     `json:"name"`
	API           API        `json:"api"`
	Provider      ProviderID `json:"provider"`
	BaseURL       string     `json:"baseUrl,omitempty"`
	Reasoning     bool       `json:"reasoning"`
	Input         []string   `json:"input,omitempty"`
	Cost          CostRates  `json:"cost"`
	ContextWindow int        `json:"contextWindow"`
	MaxTokens     int        `json:"maxTokens"`
}

// TextContent is a text block.
type TextContent struct {
	Type string `json:"type"` // "text"
	Text string `json:"text"`
}

// ThinkingContent is a reasoning/thinking block.
type ThinkingContent struct {
	Type     string `json:"type"` // "thinking"
	Thinking string `json:"thinking"`
	Redacted bool   `json:"redacted,omitempty"`
}

// ImageContent is a base64-encoded image.
type ImageContent struct {
	Type     string `json:"type"` // "image"
	Data     string `json:"data"`
	MIMEType string `json:"mimeType"`
}

// ToolCall is a model-requested tool invocation.
type ToolCall struct {
	Type      string         `json:"type"` // "toolCall"
	ID        string         `json:"id"`
	Name      string         `json:"name"`
	Arguments map[string]any `json:"arguments"`
}

// ContentPart is one block inside a user or assistant message.
// Exactly one of the pointer fields is set.
type ContentPart struct {
	Text     *TextContent     `json:"text,omitempty"`
	Thinking *ThinkingContent `json:"thinking,omitempty"`
	Image    *ImageContent    `json:"image,omitempty"`
	ToolCall *ToolCall        `json:"toolCall,omitempty"`
}

// UserMessage is a human turn.
type UserMessage struct {
	Role      string        `json:"role"` // "user"
	Content   []ContentPart `json:"content"`
	Timestamp int64         `json:"timestamp"`
}

// AssistantMessage is a model turn.
type AssistantMessage struct {
	Role         string        `json:"role"` // "assistant"
	Content      []ContentPart `json:"content"`
	API          API           `json:"api"`
	Provider     ProviderID    `json:"provider"`
	Model        string        `json:"model"`
	Usage        Usage         `json:"usage"`
	StopReason   StopReason    `json:"stopReason"`
	ErrorMessage string        `json:"errorMessage,omitempty"`
	Timestamp    int64         `json:"timestamp"`
}

// ToolResultMessage is the result of a tool call.
type ToolResultMessage struct {
	Role       string        `json:"role"` // "toolResult"
	ToolCallID string        `json:"toolCallId"`
	ToolName   string        `json:"toolName"`
	Content    []ContentPart `json:"content"`
	Details    any           `json:"details,omitempty"`
	IsError    bool          `json:"isError"`
	Timestamp  int64         `json:"timestamp"`
}

// Message is a transcript entry understood by the LLM boundary.
type Message interface {
	messageRole() string
}

func (m UserMessage) messageRole() string      { return "user" }
func (m AssistantMessage) messageRole() string { return "assistant" }
func (m ToolResultMessage) messageRole() string {
	return "toolResult"
}

// Tool describes a callable function exposed to the model.
// Parameters is a JSON Schema document.
type Tool struct {
	Name        string          `json:"name"`
	Description string          `json:"description"`
	Parameters  json.RawMessage `json:"parameters"`
}

// Context is the prompt payload for one model call.
type Context struct {
	SystemPrompt string    `json:"systemPrompt,omitempty"`
	Messages     []Message `json:"messages"`
	Tools        []Tool    `json:"tools,omitempty"`
}

// StreamOptions are shared request options for streaming calls.
type StreamOptions struct {
	APIKey      string
	Temperature *float64
	MaxTokens   *int
	SessionID   string
}

// SimpleStreamOptions adds reasoning level for the simple stream path.
type SimpleStreamOptions struct {
	StreamOptions
	Reasoning ThinkingLevel
}

// AssistantMessageEvent is one item in an assistant stream.
type AssistantMessageEvent struct {
	Type         string            `json:"type"`
	ContentIndex int               `json:"contentIndex,omitempty"`
	Delta        string            `json:"delta,omitempty"`
	Content      string            `json:"content,omitempty"`
	ToolCall     *ToolCall         `json:"toolCall,omitempty"`
	Partial      *AssistantMessage `json:"partial,omitempty"`
	Message      *AssistantMessage `json:"message,omitempty"`
	Error        *AssistantMessage `json:"error,omitempty"`
	Reason       StopReason        `json:"reason,omitempty"`
}

// Assistant event type constants.
const (
	EventStart         = "start"
	EventTextStart     = "text_start"
	EventTextDelta     = "text_delta"
	EventTextEnd       = "text_end"
	EventThinkingStart = "thinking_start"
	EventThinkingDelta = "thinking_delta"
	EventThinkingEnd   = "thinking_end"
	EventToolCallStart = "toolcall_start"
	EventToolCallDelta = "toolcall_delta"
	EventToolCallEnd   = "toolcall_end"
	EventDone          = "done"
	EventError         = "error"
)

// EmptyUsage returns a zero Usage value.
func EmptyUsage() Usage {
	return Usage{}
}

// TextPart builds a text content part.
func TextPart(text string) ContentPart {
	return ContentPart{Text: &TextContent{Type: "text", Text: text}}
}

// ThinkingPart builds a thinking/reasoning content part.
func ThinkingPart(thinking string) ContentPart {
	return ContentPart{Thinking: &ThinkingContent{Type: "thinking", Thinking: thinking}}
}

// NewUserMessage builds a user message from plain text.
func NewUserMessage(text string, timestampMS int64) UserMessage {
	return UserMessage{
		Role:      "user",
		Content:   []ContentPart{TextPart(text)},
		Timestamp: timestampMS,
	}
}
