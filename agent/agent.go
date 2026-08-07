package agent

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/vinoMamba/pigo/ai"
)

// Agent is a stateful wrapper around the low-level loop.
type Agent struct {
	mu sync.Mutex

	state    AgentState
	streamFn ai.StreamFn

	convertToLLM        func(messages []AgentMessage) []ai.Message
	transformContext    func(ctx context.Context, messages []AgentMessage) ([]AgentMessage, error)
	getAPIKey           func(provider string) (string, error)
	shouldStopAfterTurn func(ctx context.Context, assistant ai.AssistantMessage, tools []ai.ToolResultMessage) (bool, error)

	steering  *messageQueue
	followUp  *messageQueue
	listeners []func(ctx context.Context, event AgentEvent) error

	runCancel context.CancelFunc
	runDone   chan struct{}
}

// Option configures New.
type Option func(*Agent) error

// WithStreamFn sets the required LLM stream function.
func WithStreamFn(fn ai.StreamFn) Option {
	return func(a *Agent) error {
		if fn == nil {
			return fmt.Errorf("agent: StreamFn is nil")
		}
		a.streamFn = fn
		return nil
	}
}

// WithModel sets the initial model.
func WithModel(m ai.Model) Option {
	return func(a *Agent) error {
		a.state.Model = m
		return nil
	}
}

// WithSystemPrompt sets the system prompt.
func WithSystemPrompt(prompt string) Option {
	return func(a *Agent) error {
		a.state.SystemPrompt = prompt
		return nil
	}
}

// WithTools sets the initial tool list (copied).
func WithTools(tools ...AgentTool) Option {
	return func(a *Agent) error {
		a.state.Tools = append([]AgentTool(nil), tools...)
		return nil
	}
}

// WithThinkingLevel sets the default reasoning level.
func WithThinkingLevel(level ai.ThinkingLevel) Option {
	return func(a *Agent) error {
		a.state.ThinkingLevel = level
		return nil
	}
}

// New constructs a stateful Agent.
func New(opts ...Option) (*Agent, error) {
	a := &Agent{
		state: AgentState{
			ThinkingLevel: ai.ThinkingOff,
			PendingTools:  make(map[string]struct{}),
		},
		convertToLLM: defaultConvertToLLM,
		steering:     newMessageQueue(QueueOneAtATime),
		followUp:     newMessageQueue(QueueOneAtATime),
	}
	for _, opt := range opts {
		if err := opt(a); err != nil {
			return nil, err
		}
	}
	if a.streamFn == nil {
		return nil, fmt.Errorf("agent: StreamFn is required (use WithStreamFn)")
	}
	return a, nil
}

// State returns a snapshot of the public agent state.
func (a *Agent) State() AgentState {
	a.mu.Lock()
	defer a.mu.Unlock()
	return cloneState(a.state)
}

// Subscribe registers an event listener. The returned func unsubscribes.
func (a *Agent) Subscribe(listener func(ctx context.Context, event AgentEvent) error) (unsubscribe func()) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.listeners = append(a.listeners, listener)
	idx := len(a.listeners) - 1
	return func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		if idx < len(a.listeners) {
			a.listeners[idx] = nil
		}
	}
}

// Prompt starts a run from plain text.
func (a *Agent) Prompt(ctx context.Context, text string) error {
	msg := ai.NewUserMessage(text, time.Now().UnixMilli())
	return a.PromptMessages(ctx, msg)
}

// PromptMessages starts a run from one or more messages.
func (a *Agent) PromptMessages(ctx context.Context, messages ...AgentMessage) error {
	a.mu.Lock()
	if a.runDone != nil {
		a.mu.Unlock()
		return fmt.Errorf("agent: already running; use Steer/FollowUp or Wait")
	}
	runCtx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	a.runCancel = cancel
	a.runDone = done
	a.state.IsStreaming = true
	a.state.ErrorMessage = ""
	streamFn := a.streamFn
	cfg := a.loopConfigLocked()
	agentCtx := AgentContext{
		SystemPrompt: a.state.SystemPrompt,
		Messages:     append([]AgentMessage(nil), a.state.Messages...),
		Tools:        append([]AgentTool(nil), a.state.Tools...),
	}
	prompts := append([]AgentMessage(nil), messages...)
	a.mu.Unlock()

	go func() {
		defer close(done)
		defer cancel()

		newMessages, err := RunLoop(runCtx, prompts, agentCtx, cfg, streamFn, a.emit)
		a.mu.Lock()
		defer a.mu.Unlock()
		a.state.Messages = append(a.state.Messages, newMessages...)
		a.state.IsStreaming = false
		a.state.StreamingMsg = nil
		a.state.PendingTools = make(map[string]struct{})
		if err != nil {
			a.state.ErrorMessage = err.Error()
		}
		a.runCancel = nil
		a.runDone = nil
	}()

	return nil
}

// Steer queues a message to inject after the current assistant turn's tools.
func (a *Agent) Steer(message AgentMessage) {
	a.steering.enqueue(message)
}

// FollowUp queues a message to run after the agent would otherwise stop.
func (a *Agent) FollowUp(message AgentMessage) {
	a.followUp.enqueue(message)
}

// SetSteeringMode controls how Steer drains (all vs one-at-a-time).
func (a *Agent) SetSteeringMode(mode QueueMode) {
	a.steering.setMode(mode)
}

// SetFollowUpMode controls how FollowUp drains (all vs one-at-a-time).
func (a *Agent) SetFollowUpMode(mode QueueMode) {
	a.followUp.setMode(mode)
}

// HasQueuedMessages reports whether steer or follow-up queues are non-empty.
func (a *Agent) HasQueuedMessages() bool {
	return a.steering.hasItems() || a.followUp.hasItems()
}

// Abort cancels the active run, if any.
func (a *Agent) Abort() {
	a.mu.Lock()
	cancel := a.runCancel
	a.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

// Wait blocks until the active run finishes (or returns immediately if idle).
func (a *Agent) Wait(ctx context.Context) error {
	a.mu.Lock()
	done := a.runDone
	a.mu.Unlock()
	if done == nil {
		return nil
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-done:
		a.mu.Lock()
		errMsg := a.state.ErrorMessage
		a.mu.Unlock()
		if errMsg != "" {
			return fmt.Errorf("agent: %s", errMsg)
		}
		return nil
	}
}

// Reset clears transcript, queues, and runtime flags.
func (a *Agent) Reset() {
	a.Abort()
	_ = a.Wait(context.Background())
	a.mu.Lock()
	defer a.mu.Unlock()
	a.state.Messages = nil
	a.state.IsStreaming = false
	a.state.StreamingMsg = nil
	a.state.PendingTools = make(map[string]struct{})
	a.state.ErrorMessage = ""
	a.steering.clear()
	a.followUp.clear()
}

func (a *Agent) loopConfigLocked() LoopConfig {
	return LoopConfig{
		Model:               a.state.Model,
		ThinkingLevel:       a.state.ThinkingLevel,
		ToolExecution:       ToolSequential,
		ConvertToLLM:        a.convertToLLM,
		TransformContext:    a.transformContext,
		GetAPIKey:           a.getAPIKey,
		ShouldStopAfterTurn: a.shouldStopAfterTurn,
		GetSteeringMessages: a.steering.drain,
		GetFollowUpMessages: a.followUp.drain,
	}
}

func (a *Agent) emit(ctx context.Context, event AgentEvent) error {
	a.mu.Lock()
	switch event.Type {
	case EventMessageUpdate:
		a.state.StreamingMsg = event.Message
	case EventToolExecutionStart:
		if a.state.PendingTools == nil {
			a.state.PendingTools = make(map[string]struct{})
		}
		a.state.PendingTools[event.ToolCallID] = struct{}{}
	case EventToolExecutionEnd:
		delete(a.state.PendingTools, event.ToolCallID)
	}
	listeners := append([]func(context.Context, AgentEvent) error(nil), a.listeners...)
	a.mu.Unlock()

	for _, l := range listeners {
		if l == nil {
			continue
		}
		if err := l(ctx, event); err != nil {
			return err
		}
	}
	return nil
}

func cloneState(s AgentState) AgentState {
	out := s
	out.Tools = append([]AgentTool(nil), s.Tools...)
	out.Messages = append([]AgentMessage(nil), s.Messages...)
	out.PendingTools = make(map[string]struct{}, len(s.PendingTools))
	for k := range s.PendingTools {
		out.PendingTools[k] = struct{}{}
	}
	return out
}
