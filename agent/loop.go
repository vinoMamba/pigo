package agent

import (
	"context"
	"fmt"

	"github.com/vinoMamba/pigo/ai"
)

// RunLoop runs a new prompt through the agent loop until the model stops
// requesting tools and no steering/follow-up messages remain.
func RunLoop(
	ctx context.Context,
	prompts []AgentMessage,
	agentCtx AgentContext,
	cfg LoopConfig,
	streamFn ai.StreamFn,
	emit EventSink,
) ([]AgentMessage, error) {
	if streamFn == nil {
		return nil, fmt.Errorf("agent: StreamFn is required")
	}
	if cfg.ConvertToLLM == nil {
		cfg.ConvertToLLM = defaultConvertToLLM
	}
	if cfg.ToolExecution == "" {
		cfg.ToolExecution = ToolSequential
	}
	if emit == nil {
		emit = func(context.Context, AgentEvent) error { return nil }
	}

	newMessages := append([]AgentMessage(nil), prompts...)
	current := AgentContext{
		SystemPrompt: agentCtx.SystemPrompt,
		Messages:     append(append([]AgentMessage(nil), agentCtx.Messages...), prompts...),
		Tools:        agentCtx.Tools,
	}

	if err := emit(ctx, AgentEvent{Type: EventAgentStart}); err != nil {
		return nil, err
	}

	pending := drainOptional(cfg.GetSteeringMessages)
	firstTurn := true

	for {
		hasMoreTools := true
		for hasMoreTools || len(pending) > 0 {
			if err := ctx.Err(); err != nil {
				_ = emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages})
				return newMessages, err
			}

			if firstTurn {
				if err := emit(ctx, AgentEvent{Type: EventTurnStart}); err != nil {
					return newMessages, err
				}
				for _, prompt := range prompts {
					if err := emitMessagePair(ctx, emit, prompt); err != nil {
						return newMessages, err
					}
				}
				firstTurn = false
			} else {
				if err := emit(ctx, AgentEvent{Type: EventTurnStart}); err != nil {
					return newMessages, err
				}
			}

			if len(pending) > 0 {
				for _, msg := range pending {
					if err := emitMessagePair(ctx, emit, msg); err != nil {
						return newMessages, err
					}
					current.Messages = append(current.Messages, msg)
					newMessages = append(newMessages, msg)
				}
				pending = nil
			}

			assistant, err := streamOneTurn(ctx, &current, cfg, streamFn, emit)
			if err != nil {
				_ = emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages})
				return newMessages, err
			}
			current.Messages = append(current.Messages, assistant)
			newMessages = append(newMessages, assistant)

			if err := emit(ctx, AgentEvent{Type: EventMessageEnd, Message: assistant}); err != nil {
				return newMessages, err
			}

			if assistant.StopReason == ai.StopError || assistant.StopReason == ai.StopAborted {
				_ = emit(ctx, AgentEvent{Type: EventTurnEnd, Message: assistant})
				_ = emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages})
				return newMessages, nil
			}

			var toolResults []ai.ToolResultMessage
			hasMoreTools = false
			if assistant.StopReason == ai.StopToolUse {
				toolByName := indexTools(current.Tools)
				toolResults, err = executeTools(ctx, assistant, toolByName, emit)
				if err != nil {
					_ = emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages})
					return newMessages, err
				}
				hasMoreTools = len(toolResults) > 0
				for _, tr := range toolResults {
					current.Messages = append(current.Messages, tr)
					newMessages = append(newMessages, tr)
				}
			}

			if err := emit(ctx, AgentEvent{
				Type:        EventTurnEnd,
				Message:     assistant,
				ToolResults: toolResults,
			}); err != nil {
				return newMessages, err
			}

			if cfg.ShouldStopAfterTurn != nil {
				stop, err := cfg.ShouldStopAfterTurn(ctx, assistant, toolResults)
				if err != nil {
					return newMessages, err
				}
				if stop {
					if err := emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages}); err != nil {
						return newMessages, err
					}
					return newMessages, nil
				}
			}

			pending = drainOptional(cfg.GetSteeringMessages)
		}

		followUps := drainOptional(cfg.GetFollowUpMessages)
		if len(followUps) == 0 {
			break
		}
		pending = followUps
	}

	if err := emit(ctx, AgentEvent{Type: EventAgentEnd, Messages: newMessages}); err != nil {
		return newMessages, err
	}
	return newMessages, nil
}

// RunLoopContinue continues from an existing context without adding a prompt.
func RunLoopContinue(
	ctx context.Context,
	agentCtx AgentContext,
	cfg LoopConfig,
	streamFn ai.StreamFn,
	emit EventSink,
) ([]AgentMessage, error) {
	if len(agentCtx.Messages) == 0 {
		return nil, fmt.Errorf("agent: cannot continue with empty context")
	}
	if _, ok := agentCtx.Messages[len(agentCtx.Messages)-1].(ai.AssistantMessage); ok {
		return nil, fmt.Errorf("agent: cannot continue from assistant message")
	}
	return RunLoop(ctx, nil, agentCtx, cfg, streamFn, emit)
}

func streamOneTurn(
	ctx context.Context,
	current *AgentContext,
	cfg LoopConfig,
	streamFn ai.StreamFn,
	emit EventSink,
) (ai.AssistantMessage, error) {
	messages := current.Messages
	if cfg.TransformContext != nil {
		transformed, err := cfg.TransformContext(ctx, messages)
		if err != nil {
			return ai.AssistantMessage{}, err
		}
		messages = transformed
	}

	tools := make([]ai.Tool, 0, len(current.Tools))
	for _, t := range current.Tools {
		tools = append(tools, t.AsAITool())
	}

	streamOpts := &ai.SimpleStreamOptions{Reasoning: cfg.ThinkingLevel}
	if cfg.GetAPIKey != nil {
		if key, err := cfg.GetAPIKey(string(cfg.Model.Provider)); err == nil {
			streamOpts.APIKey = key
		}
	}

	stream := streamFn(ctx, cfg.Model, ai.Context{
		SystemPrompt: current.SystemPrompt,
		Messages:     cfg.ConvertToLLM(messages),
		Tools:        tools,
	}, streamOpts)

	return consumeAssistantStream(ctx, stream, emit)
}

func consumeAssistantStream(
	ctx context.Context,
	stream *ai.AssistantMessageStream,
	emit EventSink,
) (ai.AssistantMessage, error) {
	var last *ai.AssistantMessage
	started := false
	events := stream.Events()

	for {
		select {
		case <-ctx.Done():
			return ai.AssistantMessage{}, ctx.Err()
		case event, ok := <-events:
			if !ok {
				if last != nil {
					return *last, nil
				}
				return stream.Result(ctx)
			}
			ev := event
			if event.Type == ai.EventStart && !started {
				started = true
				msg := AgentMessage(ai.AssistantMessage{Role: "assistant", StopReason: ai.StopPending})
				if event.Partial != nil {
					msg = *event.Partial
				}
				if err := emit(ctx, AgentEvent{Type: EventMessageStart, Message: msg}); err != nil {
					return ai.AssistantMessage{}, err
				}
			}
			if event.Partial != nil {
				last = event.Partial
				if err := emit(ctx, AgentEvent{
					Type:                  EventMessageUpdate,
					Message:               *event.Partial,
					AssistantMessageEvent: &ev,
				}); err != nil {
					return ai.AssistantMessage{}, err
				}
			}
			if event.Type == ai.EventDone && event.Message != nil {
				return *event.Message, nil
			}
			if event.Type == ai.EventError && event.Error != nil {
				return *event.Error, nil
			}
		}
	}
}

func drainOptional(fn func() []AgentMessage) []AgentMessage {
	if fn == nil {
		return nil
	}
	return fn()
}

func indexTools(tools []AgentTool) map[string]AgentTool {
	out := make(map[string]AgentTool, len(tools))
	for _, t := range tools {
		out[t.Name] = t
	}
	return out
}

func emitMessagePair(ctx context.Context, emit EventSink, msg AgentMessage) error {
	if err := emit(ctx, AgentEvent{Type: EventMessageStart, Message: msg}); err != nil {
		return err
	}
	return emit(ctx, AgentEvent{Type: EventMessageEnd, Message: msg})
}
