package ai

import (
	"context"
	"sync"
)

// StreamFn is the LLM call contract used by agent loops.
//
// Contract:
//   - Must not fail via a returned error for request/model/runtime failures.
//   - Failures are encoded in the stream as EventError with StopError/StopAborted.
type StreamFn func(ctx context.Context, model Model, context Context, opts *SimpleStreamOptions) *AssistantMessageStream

// AssistantMessageStream is a push-based event stream that ends with a final message.
type AssistantMessageStream struct {
	mu     sync.Mutex
	cond   *sync.Cond
	queue  []AssistantMessageEvent
	closed bool
	final  *AssistantMessage
	done   chan struct{}
}

// NewAssistantMessageStream creates an open stream. Callers Push events then End.
func NewAssistantMessageStream() *AssistantMessageStream {
	s := &AssistantMessageStream{done: make(chan struct{})}
	s.cond = sync.NewCond(&s.mu)
	return s
}

// Events returns a channel that receives all events until the stream ends.
// Prefer ranging this from a single consumer goroutine.
func (s *AssistantMessageStream) Events() <-chan AssistantMessageEvent {
	ch := make(chan AssistantMessageEvent, 16)
	go func() {
		defer close(ch)
		for {
			s.mu.Lock()
			for len(s.queue) == 0 && !s.closed {
				s.cond.Wait()
			}
			if len(s.queue) == 0 && s.closed {
				s.mu.Unlock()
				return
			}
			ev := s.queue[0]
			s.queue = s.queue[1:]
			s.mu.Unlock()
			ch <- ev
		}
	}()
	return ch
}

// Push appends an event. Must not be called after End.
func (s *AssistantMessageStream) Push(event AssistantMessageEvent) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.queue = append(s.queue, event)
	if event.Type == EventDone && event.Message != nil {
		msg := *event.Message
		s.final = &msg
	}
	if event.Type == EventError && event.Error != nil {
		msg := *event.Error
		s.final = &msg
	}
	s.cond.Signal()
	s.mu.Unlock()
}

// End closes the event stream. Optional final overrides the buffered result.
func (s *AssistantMessageStream) End(final *AssistantMessage) {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	if final != nil {
		msg := *final
		s.final = &msg
	}
	s.closed = true
	s.cond.Broadcast()
	close(s.done)
	s.mu.Unlock()
}

// Result waits for the terminal AssistantMessage (done or error).
func (s *AssistantMessageStream) Result(ctx context.Context) (AssistantMessage, error) {
	select {
	case <-ctx.Done():
		return AssistantMessage{}, ctx.Err()
	case <-s.done:
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.final == nil {
		return AssistantMessage{
			Role:         "assistant",
			StopReason:   StopError,
			ErrorMessage: "ai: stream ended without result",
		}, nil
	}
	return *s.final, nil
}
