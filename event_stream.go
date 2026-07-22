package pigo

import (
	"context"
	"errors"
	"sync"
)

type EventType string

const (
	EventStart         EventType = "start"
	EventTextStart     EventType = "text_start"
	EventTextDelta     EventType = "text_delta"
	EventTextEnd       EventType = "text_end"
	EventThinkingStart EventType = "thinking_start"
	EventThinkingDelta EventType = "thinking_delta"
	EventThinkingEnd   EventType = "thinking_end"
	EventToolCallStart EventType = "toolcall_start"
	EventToolCallDelta EventType = "toolcall_delta"
	EventToolCallEnd   EventType = "toolcall_end"
	EventDone          EventType = "done"
	EventError         EventType = "error"
)

var (
	ErrStreamClosed           = errors.New("pigo: stream is already complete")
	ErrInvalidTerminalEvent   = errors.New("pigo: terminal event is missing its final message")
	ErrTerminalReasonMismatch = errors.New("pigo: terminal event reason does not match its final message")
)

// AssistantMessageEvent represents both streaming deltas and terminal output.
// Partial is a provider-owned snapshot of the message assembled so far.
type AssistantMessageEvent struct {
	Type         EventType
	ContentIndex int
	Delta        string
	Content      string
	Partial      *AssistantMessage
	ToolCall     *ToolCall
	Reason       StopReason
	Message      *AssistantMessage
	Error        *AssistantMessage
}

func (e AssistantMessageEvent) terminalMessage() (*AssistantMessage, bool) {
	switch e.Type {
	case EventDone:
		return e.Message, true
	case EventError:
		return e.Error, true
	default:
		return nil, false
	}
}

// AssistantMessageEventStream is a single-producer, single-consumer event stream.
// Push never waits for a consumer, so Result can be awaited without draining
// events first. Consumers should use one Next loop per stream.
type AssistantMessageEventStream struct {
	mu     sync.Mutex
	queue  []AssistantMessageEvent
	notify chan struct{}
	done   chan struct{}
	closed bool
	result AssistantMessage
}

func CreateAssistantMessageEventStream() *AssistantMessageEventStream {
	return &AssistantMessageEventStream{
		notify: make(chan struct{}),
		done:   make(chan struct{}),
	}
}

// Push appends an event. A done or error event atomically stores the final
// message and closes the stream after the terminal event has been queued.
func (s *AssistantMessageEventStream) Push(event AssistantMessageEvent) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	if s.closed {
		return ErrStreamClosed
	}

	message, terminal := event.terminalMessage()
	if terminal && message == nil {
		return ErrInvalidTerminalEvent
	}
	if terminal {
		if event.Reason == "" {
			event.Reason = message.StopReason
		}
		if event.Reason != message.StopReason {
			return ErrTerminalReasonMismatch
		}
		if event.Type == EventDone && event.Reason.IsTerminalError() {
			return ErrInvalidTerminalEvent
		}
		if event.Type == EventError && !event.Reason.IsTerminalError() {
			return ErrInvalidTerminalEvent
		}
		if !event.Reason.Valid() {
			return ErrInvalidTerminalEvent
		}
	}

	s.queue = append(s.queue, event)
	close(s.notify)
	s.notify = make(chan struct{})

	if terminal {
		s.result = *message
		s.closed = true
		close(s.done)
	}
	return nil
}

// Next waits for the next event. ok is false after the terminal event has
// already been consumed. A waiting context does not cancel the underlying
// provider request; providers receive their own context through Provider.Stream.
func (s *AssistantMessageEventStream) Next(ctx context.Context) (event AssistantMessageEvent, ok bool, err error) {
	for {
		s.mu.Lock()
		if len(s.queue) > 0 {
			event = s.queue[0]
			var zero AssistantMessageEvent
			s.queue[0] = zero
			s.queue = s.queue[1:]
			s.mu.Unlock()
			return event, true, nil
		}
		if s.closed {
			s.mu.Unlock()
			return AssistantMessageEvent{}, false, nil
		}
		notify := s.notify
		s.mu.Unlock()

		select {
		case <-notify:
		case <-ctx.Done():
			return AssistantMessageEvent{}, false, ctx.Err()
		}
	}
}

// Result waits for the terminal event. Provider and abort failures are encoded
// in the returned AssistantMessage; err only reports failure to wait.
func (s *AssistantMessageEventStream) Result(ctx context.Context) (AssistantMessage, error) {
	select {
	case <-s.done:
		s.mu.Lock()
		result := s.result
		s.mu.Unlock()
		return result, nil
	case <-ctx.Done():
		return AssistantMessage{}, ctx.Err()
	}
}

func (s *AssistantMessageEventStream) Complete() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}
