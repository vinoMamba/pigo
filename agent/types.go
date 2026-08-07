package agent

import (
	"context"
	"encoding/json"

	"github.com/vinoMamba/pigo/ai"
)

// ToolExecutionMode controls how tool calls in one assistant message run.
type ToolExecutionMode string

const (
	ToolSequential ToolExecutionMode = "sequential"
	ToolParallel   ToolExecutionMode = "parallel"
)

// QueueMode controls how queued user messages are drained.
type QueueMode string

const (
	QueueAll        QueueMode = "all"
	QueueOneAtATime QueueMode = "one-at-a-time"
)

// AgentMessage is a transcript entry. Phase 1 uses ai.Message only;
// custom app messages can be added later.
type AgentMessage = ai.Message

// AgentToolResult is the outcome of a tool execute call.
type AgentToolResult struct {
	Content   []ai.ContentPart `json:"content"`
	Details   any              `json:"details,omitempty"`
	IsError   bool             `json:"isError,omitempty"`
	Terminate bool             `json:"terminate,omitempty"`
}

// ToolUpdateFunc streams partial tool results during execute.
type ToolUpdateFunc func(partial AgentToolResult)

// AgentTool is an ai.Tool plus an execute implementation.
type AgentTool struct {
	Name        string
	Description string
	Parameters  json.RawMessage
	Label       string
	Execute     func(
		ctx context.Context,
		toolCallID string,
		args map[string]any,
		onUpdate ToolUpdateFunc,
	) (AgentToolResult, error)
	ExecutionMode ToolExecutionMode
}

// AsAITool converts to the LLM-facing tool schema.
func (t AgentTool) AsAITool() ai.Tool {
	return ai.Tool{
		Name:        t.Name,
		Description: t.Description,
		Parameters:  t.Parameters,
	}
}

// AgentContext is the loop input snapshot.
type AgentContext struct {
	SystemPrompt string
	Messages     []AgentMessage
	Tools        []AgentTool
}

// AgentState is the public mutable view of a stateful Agent.
type AgentState struct {
	SystemPrompt  string
	Model         ai.Model
	ThinkingLevel ai.ThinkingLevel
	Tools         []AgentTool
	Messages      []AgentMessage
	IsStreaming   bool
	StreamingMsg  AgentMessage
	PendingTools  map[string]struct{}
	ErrorMessage  string
}

// AgentEvent is a lifecycle event for UI / observers.
type AgentEvent struct {
	Type                  string
	Messages              []AgentMessage
	Message               AgentMessage
	ToolResults           []ai.ToolResultMessage
	AssistantMessageEvent *ai.AssistantMessageEvent
	ToolCallID            string
	ToolName              string
	Args                  map[string]any
	PartialResult         any
	Result                any
	IsError               bool
}

// Agent event type constants.
const (
	EventAgentStart          = "agent_start"
	EventAgentEnd            = "agent_end"
	EventTurnStart           = "turn_start"
	EventTurnEnd             = "turn_end"
	EventMessageStart        = "message_start"
	EventMessageUpdate       = "message_update"
	EventMessageEnd          = "message_end"
	EventToolExecutionStart  = "tool_execution_start"
	EventToolExecutionUpdate = "tool_execution_update"
	EventToolExecutionEnd    = "tool_execution_end"
)

// EventSink receives loop events.
type EventSink func(ctx context.Context, event AgentEvent) error

// LoopConfig configures one low-level loop run.
type LoopConfig struct {
	Model               ai.Model
	ThinkingLevel       ai.ThinkingLevel
	ToolExecution       ToolExecutionMode
	ConvertToLLM        func(messages []AgentMessage) []ai.Message
	TransformContext    func(ctx context.Context, messages []AgentMessage) ([]AgentMessage, error)
	GetAPIKey           func(provider string) (string, error)
	ShouldStopAfterTurn func(
		ctx context.Context,
		assistant ai.AssistantMessage,
		tools []ai.ToolResultMessage,
	) (bool, error)

	// GetSteeringMessages drains messages to inject after the current turn's
	// tools finish (before the next LLM call). Must not fail; return nil if empty.
	GetSteeringMessages func() []AgentMessage

	// GetFollowUpMessages drains messages after the agent would otherwise stop.
	// Must not fail; return nil if empty.
	GetFollowUpMessages func() []AgentMessage
}
