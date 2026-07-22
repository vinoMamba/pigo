package pigo

import (
	"context"
	"errors"
	"testing"
)

func TestAssistantMessageEventStreamResultDoesNotRequireDrainingEvents(t *testing.T) {
	stream := CreateAssistantMessageEventStream()
	partial := AssistantMessage{Model: "test-model", StopReason: StopReasonStop}
	final := AssistantMessage{Model: "test-model", StopReason: StopReasonStop, Timestamp: 10}

	if err := stream.Push(AssistantMessageEvent{Type: EventStart, Partial: &partial}); err != nil {
		t.Fatalf("Push(start) error = %v", err)
	}
	if err := stream.Push(AssistantMessageEvent{Type: EventTextDelta, Delta: "hello", Partial: &partial}); err != nil {
		t.Fatalf("Push(delta) error = %v", err)
	}
	if err := stream.Push(AssistantMessageEvent{
		Type:    EventDone,
		Reason:  StopReasonStop,
		Message: &final,
	}); err != nil {
		t.Fatalf("Push(done) error = %v", err)
	}

	result, err := stream.Result(context.Background())
	if err != nil {
		t.Fatalf("Result() error = %v", err)
	}
	if result.Model != final.Model || result.StopReason != StopReasonStop {
		t.Fatalf("Result() = %+v", result)
	}

	var eventTypes []EventType
	for {
		event, ok, err := stream.Next(context.Background())
		if err != nil {
			t.Fatalf("Next() error = %v", err)
		}
		if !ok {
			break
		}
		eventTypes = append(eventTypes, event.Type)
	}
	want := []EventType{EventStart, EventTextDelta, EventDone}
	if len(eventTypes) != len(want) {
		t.Fatalf("event types = %v, want %v", eventTypes, want)
	}
	for i := range want {
		if eventTypes[i] != want[i] {
			t.Fatalf("event types = %v, want %v", eventTypes, want)
		}
	}

	if err := stream.Push(AssistantMessageEvent{Type: EventTextDelta}); !errors.Is(err, ErrStreamClosed) {
		t.Fatalf("Push(after terminal) error = %v, want %v", err, ErrStreamClosed)
	}
}

func TestAssistantMessageEventStreamRejectsTerminalEventWithoutMessage(t *testing.T) {
	stream := CreateAssistantMessageEventStream()
	if err := stream.Push(AssistantMessageEvent{Type: EventError}); !errors.Is(err, ErrInvalidTerminalEvent) {
		t.Fatalf("Push(error) error = %v, want %v", err, ErrInvalidTerminalEvent)
	}
	if stream.Complete() {
		t.Fatal("invalid terminal event completed stream")
	}
}

func TestAssistantMessageEventStreamValidatesTerminalReason(t *testing.T) {
	tests := []struct {
		name  string
		event AssistantMessageEvent
		err   error
	}{
		{
			name: "mismatch",
			event: AssistantMessageEvent{
				Type:    EventDone,
				Reason:  StopReasonLength,
				Message: &AssistantMessage{StopReason: StopReasonStop},
			},
			err: ErrTerminalReasonMismatch,
		},
		{
			name: "error reason on done event",
			event: AssistantMessageEvent{
				Type:    EventDone,
				Reason:  StopReasonError,
				Message: &AssistantMessage{StopReason: StopReasonError},
			},
			err: ErrInvalidTerminalEvent,
		},
		{
			name: "successful reason on error event",
			event: AssistantMessageEvent{
				Type:   EventError,
				Reason: StopReasonStop,
				Error:  &AssistantMessage{StopReason: StopReasonStop},
			},
			err: ErrInvalidTerminalEvent,
		},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			stream := CreateAssistantMessageEventStream()
			if err := stream.Push(test.event); !errors.Is(err, test.err) {
				t.Fatalf("Push() error = %v, want %v", err, test.err)
			}
			if stream.Complete() {
				t.Fatal("invalid terminal event completed stream")
			}
		})
	}
}

func TestAssistantMessageEventStreamDerivesTerminalReason(t *testing.T) {
	stream := CreateAssistantMessageEventStream()
	message := AssistantMessage{StopReason: StopReasonLength}
	if err := stream.Push(AssistantMessageEvent{Type: EventDone, Message: &message}); err != nil {
		t.Fatalf("Push() error = %v", err)
	}
	event, ok, err := stream.Next(context.Background())
	if err != nil {
		t.Fatalf("Next() error = %v", err)
	}
	if !ok || event.Reason != StopReasonLength {
		t.Fatalf("Next() = (%+v, %v), want reason length", event, ok)
	}
}

func TestAssistantMessageEventStreamWaitHonorsContext(t *testing.T) {
	stream := CreateAssistantMessageEventStream()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	if _, _, err := stream.Next(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Next() error = %v, want context.Canceled", err)
	}
	if _, err := stream.Result(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Result() error = %v, want context.Canceled", err)
	}
}

func TestAssistantMessageEventStreamErrorResultIsAValue(t *testing.T) {
	stream := CreateAssistantMessageEventStream()
	final := AssistantMessage{
		StopReason:   StopReasonError,
		ErrorMessage: "provider failed",
	}
	if err := stream.Push(AssistantMessageEvent{
		Type:   EventError,
		Reason: StopReasonError,
		Error:  &final,
	}); err != nil {
		t.Fatalf("Push(error) error = %v", err)
	}

	result, err := stream.Result(context.Background())
	if err != nil {
		t.Fatalf("Result() error = %v", err)
	}
	if result.StopReason != StopReasonError || result.ErrorMessage != "provider failed" {
		t.Fatalf("Result() = %+v", result)
	}
}
