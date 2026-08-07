package agent

import (
	"context"
	"fmt"
	"time"

	"github.com/vinoMamba/pigo/ai"
)

func executeTools(
	ctx context.Context,
	assistant ai.AssistantMessage,
	toolByName map[string]AgentTool,
	emit EventSink,
) ([]ai.ToolResultMessage, error) {
	var results []ai.ToolResultMessage
	for _, part := range assistant.Content {
		if part.ToolCall == nil {
			continue
		}
		call := part.ToolCall
		tool, ok := toolByName[call.Name]
		if !ok {
			tr := toolErrorResult(call, fmt.Sprintf("unknown tool %q", call.Name))
			results = append(results, tr)
			if err := emitToolEvents(ctx, emit, call, tr); err != nil {
				return nil, err
			}
			continue
		}

		if err := emit(ctx, AgentEvent{
			Type:       EventToolExecutionStart,
			ToolCallID: call.ID,
			ToolName:   call.Name,
			Args:       call.Arguments,
		}); err != nil {
			return nil, err
		}

		result, err := tool.Execute(ctx, call.ID, call.Arguments, func(partial AgentToolResult) {
			_ = emit(ctx, AgentEvent{
				Type:          EventToolExecutionUpdate,
				ToolCallID:    call.ID,
				ToolName:      call.Name,
				Args:          call.Arguments,
				PartialResult: partial,
			})
		})
		if err != nil {
			tr := toolErrorResult(call, err.Error())
			results = append(results, tr)
			if err := emit(ctx, AgentEvent{
				Type:       EventToolExecutionEnd,
				ToolCallID: call.ID,
				ToolName:   call.Name,
				Result:     tr,
				IsError:    true,
			}); err != nil {
				return nil, err
			}
			if err := emitMessagePair(ctx, emit, tr); err != nil {
				return nil, err
			}
			continue
		}

		tr := ai.ToolResultMessage{
			Role:       "toolResult",
			ToolCallID: call.ID,
			ToolName:   call.Name,
			Content:    result.Content,
			Details:    result.Details,
			IsError:    result.IsError,
			Timestamp:  time.Now().UnixMilli(),
		}
		results = append(results, tr)
		if err := emit(ctx, AgentEvent{
			Type:       EventToolExecutionEnd,
			ToolCallID: call.ID,
			ToolName:   call.Name,
			Result:     result,
			IsError:    result.IsError,
		}); err != nil {
			return nil, err
		}
		if err := emitMessagePair(ctx, emit, tr); err != nil {
			return nil, err
		}
	}
	return results, nil
}

func emitToolEvents(ctx context.Context, emit EventSink, call *ai.ToolCall, tr ai.ToolResultMessage) error {
	if err := emit(ctx, AgentEvent{
		Type: EventToolExecutionStart, ToolCallID: call.ID, ToolName: call.Name, Args: call.Arguments,
	}); err != nil {
		return err
	}
	if err := emit(ctx, AgentEvent{
		Type: EventToolExecutionEnd, ToolCallID: call.ID, ToolName: call.Name, Result: tr, IsError: true,
	}); err != nil {
		return err
	}
	return emitMessagePair(ctx, emit, tr)
}

func toolErrorResult(call *ai.ToolCall, msg string) ai.ToolResultMessage {
	return ai.ToolResultMessage{
		Role:       "toolResult",
		ToolCallID: call.ID,
		ToolName:   call.Name,
		Content:    []ai.ContentPart{ai.TextPart(msg)},
		IsError:    true,
		Timestamp:  time.Now().UnixMilli(),
	}
}
