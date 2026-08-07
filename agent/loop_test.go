package agent_test

import (
	"context"
	"testing"

	"github.com/vinoMamba/pigo/agent"
	"github.com/vinoMamba/pigo/ai"
)

func TestRunLoopFauxEcho(t *testing.T) {
	models, err := ai.NewModels(ai.WithProvider(ai.FauxProvider{Reply: "pong"}))
	if err != nil {
		t.Fatal(err)
	}
	model, ok := models.FindModel(string(ai.FauxProviderID), ai.FauxModelID)
	if !ok {
		t.Fatal("missing faux model")
	}

	ctx := context.Background()
	prompt := ai.NewUserMessage("ping", 1)
	messages, err := agent.RunLoop(
		ctx,
		[]agent.AgentMessage{prompt},
		agent.AgentContext{SystemPrompt: "test"},
		agent.LoopConfig{Model: model},
		models.AsStreamFn(),
		nil,
	)
	if err != nil {
		t.Fatal(err)
	}
	if len(messages) != 2 {
		t.Fatalf("got %d messages, want 2", len(messages))
	}
	assistant, ok := messages[1].(ai.AssistantMessage)
	if !ok {
		t.Fatalf("want AssistantMessage, got %T", messages[1])
	}
	if assistant.StopReason != ai.StopNormal {
		t.Fatalf("stop reason = %s", assistant.StopReason)
	}
	if len(assistant.Content) == 0 || assistant.Content[0].Text == nil {
		t.Fatal("missing text content")
	}
	if got := assistant.Content[0].Text.Text; got != "pong" {
		t.Fatalf("text = %q, want pong", got)
	}
}

func TestAgentPrompt(t *testing.T) {
	models, err := ai.NewModels(ai.WithProvider(ai.FauxProvider{Reply: "ok"}))
	if err != nil {
		t.Fatal(err)
	}
	model, _ := models.FindModel(string(ai.FauxProviderID), ai.FauxModelID)

	a, err := agent.New(
		agent.WithStreamFn(models.AsStreamFn()),
		agent.WithModel(model),
	)
	if err != nil {
		t.Fatal(err)
	}

	ctx := context.Background()
	if err := a.Prompt(ctx, "hi"); err != nil {
		t.Fatal(err)
	}
	if err := a.Wait(ctx); err != nil {
		t.Fatal(err)
	}
	st := a.State()
	if len(st.Messages) < 2 {
		t.Fatalf("messages = %d, want >= 2", len(st.Messages))
	}
}
