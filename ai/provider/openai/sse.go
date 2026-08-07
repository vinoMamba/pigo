package openai

import (
	"encoding/json"
	"strings"

	"github.com/vinoMamba/pigo/ai"
)

type chatChunk struct {
	Choices []chatChunkChoice `json:"choices"`
	Usage   *chatUsage        `json:"usage,omitempty"`
}

type chatChunkChoice struct {
	Delta        chatDelta `json:"delta"`
	FinishReason *string   `json:"finish_reason"`
}

type chatDelta struct {
	Content          *string             `json:"content,omitempty"`
	ReasoningContent *string             `json:"reasoning_content,omitempty"`
	Reasoning        *string             `json:"reasoning,omitempty"`
	ToolCalls        []chatToolCallDelta `json:"tool_calls,omitempty"`
}

type chatToolCallDelta struct {
	Index    int    `json:"index"`
	ID       string `json:"id,omitempty"`
	Function *struct {
		Name      string `json:"name,omitempty"`
		Arguments string `json:"arguments,omitempty"`
	} `json:"function,omitempty"`
}

type chatUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type toolCallBuf struct {
	id           string
	name         string
	arguments    strings.Builder
	contentIndex int
}

func applyUsage(output *ai.AssistantMessage, usage *chatUsage) {
	if usage == nil {
		return
	}
	output.Usage.Input = usage.PromptTokens
	output.Usage.Output = usage.CompletionTokens
	output.Usage.TotalTokens = usage.TotalTokens
}

func appendTextDelta(
	output *ai.AssistantMessage,
	s *ai.AssistantMessageStream,
	textIndex int,
	delta string,
) int {
	if textIndex < 0 {
		output.Content = append(output.Content, ai.TextPart(""))
		textIndex = len(output.Content) - 1
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventTextStart, ContentIndex: textIndex, Partial: &snap,
		})
	}
	output.Content[textIndex].Text.Text += delta
	snap := *output
	s.Push(ai.AssistantMessageEvent{
		Type: ai.EventTextDelta, ContentIndex: textIndex, Delta: delta, Partial: &snap,
	})
	return textIndex
}

func appendThinkingDelta(
	output *ai.AssistantMessage,
	s *ai.AssistantMessageStream,
	thinkingIndex int,
	delta string,
) int {
	if thinkingIndex < 0 {
		output.Content = append(output.Content, ai.ThinkingPart(""))
		thinkingIndex = len(output.Content) - 1
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventThinkingStart, ContentIndex: thinkingIndex, Partial: &snap,
		})
	}
	output.Content[thinkingIndex].Thinking.Thinking += delta
	snap := *output
	s.Push(ai.AssistantMessageEvent{
		Type: ai.EventThinkingDelta, ContentIndex: thinkingIndex, Delta: delta, Partial: &snap,
	})
	return thinkingIndex
}

func reasoningDelta(delta chatDelta) string {
	if delta.ReasoningContent != nil && *delta.ReasoningContent != "" {
		return *delta.ReasoningContent
	}
	if delta.Reasoning != nil && *delta.Reasoning != "" {
		return *delta.Reasoning
	}
	return ""
}

func appendToolDelta(
	output *ai.AssistantMessage,
	s *ai.AssistantMessageStream,
	tools map[int]*toolCallBuf,
	tc chatToolCallDelta,
) {
	buf := tools[tc.Index]
	if buf == nil {
		call := &ai.ToolCall{Type: "toolCall", Arguments: map[string]any{}}
		output.Content = append(output.Content, ai.ContentPart{ToolCall: call})
		buf = &toolCallBuf{contentIndex: len(output.Content) - 1}
		tools[tc.Index] = buf
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventToolCallStart, ContentIndex: buf.contentIndex, Partial: &snap,
		})
	}
	if tc.ID != "" {
		buf.id = tc.ID
		output.Content[buf.contentIndex].ToolCall.ID = tc.ID
	}
	if tc.Function != nil {
		if tc.Function.Name != "" {
			buf.name = tc.Function.Name
			output.Content[buf.contentIndex].ToolCall.Name = tc.Function.Name
		}
		if tc.Function.Arguments != "" {
			buf.arguments.WriteString(tc.Function.Arguments)
			snap := *output
			s.Push(ai.AssistantMessageEvent{
				Type: ai.EventToolCallDelta, ContentIndex: buf.contentIndex,
				Delta: tc.Function.Arguments, Partial: &snap,
			})
		}
	}
}

func finalizeTools(
	output *ai.AssistantMessage,
	s *ai.AssistantMessageStream,
	tools map[int]*toolCallBuf,
) {
	for _, buf := range tools {
		call := output.Content[buf.contentIndex].ToolCall
		if buf.id != "" {
			call.ID = buf.id
		}
		if buf.name != "" {
			call.Name = buf.name
		}
		args := map[string]any{}
		if raw := buf.arguments.String(); raw != "" {
			if err := json.Unmarshal([]byte(raw), &args); err != nil {
				args = map[string]any{"_raw": raw}
			}
		}
		call.Arguments = args
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventToolCallEnd, ContentIndex: buf.contentIndex, ToolCall: call, Partial: &snap,
		})
	}
}

func mapFinishReason(reason string) ai.StopReason {
	switch reason {
	case "", "stop":
		return ai.StopNormal
	case "length":
		return ai.StopLength
	case "tool_calls", "function_call":
		return ai.StopToolUse
	default:
		return ai.StopNormal
	}
}

func hasToolCall(msg ai.AssistantMessage) bool {
	for _, p := range msg.Content {
		if p.ToolCall != nil {
			return true
		}
	}
	return false
}
