package agent_test

import (
	"context"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vinoMamba/pigo/agent"
	"github.com/vinoMamba/pigo/ai"
)

func TestFollowUpContinuesLoop(t *testing.T) {
	var calls atomic.Int32
	streamFn := func(
		ctx context.Context,
		model ai.Model,
		c ai.Context,
		_ *ai.SimpleStreamOptions,
	) *ai.AssistantMessageStream {
		n := calls.Add(1)
		text := "first"
		if n > 1 {
			text = "second"
		}
		return immediateText(model, text)
	}

	a, err := agent.New(
		agent.WithStreamFn(streamFn),
		agent.WithModel(ai.Model{ID: "m", Provider: "test", API: "test"}),
	)
	if err != nil {
		t.Fatal(err)
	}

	a.FollowUp(ai.NewUserMessage("again", 2))
	ctx := context.Background()
	if err := a.Prompt(ctx, "hi"); err != nil {
		t.Fatal(err)
	}
	if err := a.Wait(ctx); err != nil {
		t.Fatal(err)
	}

	st := a.State()
	if calls.Load() != 2 {
		t.Fatalf("llm calls = %d, want 2", calls.Load())
	}
	if len(st.Messages) != 4 {
		t.Fatalf("messages = %d, want 4: %#v", len(st.Messages), st.Messages)
	}
}

func TestSteerInjectedBeforeNextTurn(t *testing.T) {
	var calls atomic.Int32
	var secondCtxLen atomic.Int32
	release := make(chan struct{})

	streamFn := func(
		ctx context.Context,
		model ai.Model,
		c ai.Context,
		_ *ai.SimpleStreamOptions,
	) *ai.AssistantMessageStream {
		n := calls.Add(1)
		if n == 1 {
			<-release
			return immediateText(model, "working")
		}
		secondCtxLen.Store(int32(len(c.Messages)))
		return immediateText(model, "steered")
	}

	a, err := agent.New(
		agent.WithStreamFn(streamFn),
		agent.WithModel(ai.Model{ID: "m", Provider: "test", API: "test"}),
	)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	if err := a.Prompt(ctx, "start"); err != nil {
		t.Fatal(err)
	}
	// Wait until first LLM call is in-flight, then steer.
	deadline := time.Now().Add(2 * time.Second)
	for calls.Load() == 0 && time.Now().Before(deadline) {
		time.Sleep(5 * time.Millisecond)
	}
	a.Steer(ai.NewUserMessage("steer", 2))
	close(release)

	if err := a.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 {
		t.Fatalf("llm calls = %d, want 2", calls.Load())
	}
	// start user + assistant working + steer user  => at least 3 before second reply
	if secondCtxLen.Load() < 3 {
		t.Fatalf("second context len = %d, want >= 3", secondCtxLen.Load())
	}
}

func immediateText(model ai.Model, text string) *ai.AssistantMessageStream {
	s := ai.NewAssistantMessageStream()
	go func() {
		msg := ai.AssistantMessage{
			Role:       "assistant",
			Content:    []ai.ContentPart{ai.TextPart(text)},
			API:        model.API,
			Provider:   model.Provider,
			Model:      model.ID,
			Usage:      ai.EmptyUsage(),
			StopReason: ai.StopNormal,
			Timestamp:  time.Now().UnixMilli(),
		}
		partial := msg
		s.Push(ai.AssistantMessageEvent{Type: ai.EventStart, Partial: &partial})
		s.Push(ai.AssistantMessageEvent{Type: ai.EventDone, Reason: ai.StopNormal, Message: &msg})
		s.End(&msg)
	}()
	return s
}
