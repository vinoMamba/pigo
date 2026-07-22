package pigo

import (
	"encoding/json"
	"testing"
)

func TestContextMarshalPreservesDiscriminators(t *testing.T) {
	arguments := json.RawMessage("{\"timezone\":\"UTC\"}")
	context := Context{
		SystemPrompt: "Be concise.",
		Messages: []Message{
			UserMessage{
				Content:   []UserContent{TextContent{Text: "What time is it?"}},
				Timestamp: 1,
			},
			AssistantMessage{
				Content: []AssistantContent{
					ThinkingContent{Thinking: "Need a tool."},
					ToolCall{ID: "call-1", Name: "get_time", Arguments: arguments},
				},
				Api:        ApiOpenAICompletions,
				Provider:   "local",
				Model:      "test-model",
				StopReason: StopReasonToolUse,
				Timestamp:  2,
			},
			ToolResultMessage{
				ToolCallID: "call-1",
				ToolName:   "get_time",
				Content:    []ToolResultContent{TextContent{Text: "12:00"}},
				Timestamp:  3,
			},
		},
	}

	encoded, err := json.Marshal(context)
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}

	var value map[string]any
	if err := json.Unmarshal(encoded, &value); err != nil {
		t.Fatalf("Unmarshal() error = %v", err)
	}
	messages := value["messages"].([]any)
	if got := messages[0].(map[string]any)["role"]; got != "user" {
		t.Fatalf("user role = %v", got)
	}
	assistant := messages[1].(map[string]any)
	if got := assistant["role"]; got != "assistant" {
		t.Fatalf("assistant role = %v", got)
	}
	content := assistant["content"].([]any)
	if got := content[0].(map[string]any)["type"]; got != "thinking" {
		t.Fatalf("thinking type = %v", got)
	}
	if got := content[1].(map[string]any)["type"]; got != "toolCall" {
		t.Fatalf("tool call type = %v", got)
	}
	if got := messages[2].(map[string]any)["role"]; got != "toolResult" {
		t.Fatalf("tool result role = %v", got)
	}
}

func TestStopReasonTerminalError(t *testing.T) {
	for _, reason := range []StopReason{StopReasonError, StopReasonAborted} {
		if !reason.IsTerminalError() {
			t.Fatalf("%q should be a terminal error", reason)
		}
	}
	for _, reason := range []StopReason{StopReasonStop, StopReasonLength, StopReasonToolUse} {
		if reason.IsTerminalError() {
			t.Fatalf("%q should not be a terminal error", reason)
		}
	}
}

func TestStopReasonValuesMatchPiContract(t *testing.T) {
	if got := string(StopReasonToolUse); got != "toolUse" {
		t.Fatalf("StopReasonToolUse = %q", got)
	}
	for _, reason := range []StopReason{
		StopReasonStop,
		StopReasonLength,
		StopReasonToolUse,
		StopReasonError,
		StopReasonAborted,
	} {
		if !reason.Valid() {
			t.Fatalf("%q should be valid", reason)
		}
	}
	if StopReason("unknown").Valid() {
		t.Fatal("unknown stop reason should be invalid")
	}
}
