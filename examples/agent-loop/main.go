package main

import (
	"context"
	"fmt"
	"os"

	"github.com/vinoMamba/pigo/agent"
	"github.com/vinoMamba/pigo/ai"
)

func main() {
	models, err := ai.NewModels(ai.WithProvider(ai.FauxProvider{}))
	if err != nil {
		fail(err)
	}
	model, ok := models.FindModel(string(ai.FauxProviderID), ai.FauxModelID)
	if !ok {
		fail(fmt.Errorf("faux model not found"))
	}

	a, err := agent.New(
		agent.WithStreamFn(models.AsStreamFn()),
		agent.WithModel(model),
		agent.WithSystemPrompt("You are a helpful assistant."),
	)
	if err != nil {
		fail(err)
	}

	a.Subscribe(func(_ context.Context, ev agent.AgentEvent) error {
		switch ev.Type {
		case agent.EventMessageUpdate:
			if ev.AssistantMessageEvent != nil && ev.AssistantMessageEvent.Type == ai.EventTextDelta {
				fmt.Print(ev.AssistantMessageEvent.Delta)
			}
		case agent.EventAgentEnd:
			fmt.Println()
		}
		return nil
	})

	ctx := context.Background()
	if err := a.Prompt(ctx, "hello from pigo"); err != nil {
		fail(err)
	}
	if err := a.Wait(ctx); err != nil {
		fail(err)
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
