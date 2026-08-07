package main

import (
	"context"
	"fmt"
	"os"

	"github.com/vinoMamba/pigo/agent"
	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/openai"
)

func main() {
	apiKey := os.Getenv("OPENAI_API_KEY")
	if apiKey == "" {
		fmt.Fprintln(os.Stderr, "OPENAI_API_KEY is required")
		os.Exit(1)
	}
	baseURL := os.Getenv("OPENAI_BASE_URL")

	p, err := openai.New(openai.Config{
		BaseURL: baseURL,
		APIKey:  apiKey,
		Models:  []ai.Model{openai.DefaultModel()},
	})
	if err != nil {
		fail(err)
	}
	models, err := ai.NewModels(ai.WithProvider(p))
	if err != nil {
		fail(err)
	}
	model := p.Models()[0]

	a, err := agent.New(
		agent.WithStreamFn(models.AsStreamFn()),
		agent.WithModel(model),
		agent.WithSystemPrompt("Reply briefly."),
	)
	if err != nil {
		fail(err)
	}
	a.Subscribe(func(_ context.Context, ev agent.AgentEvent) error {
		if ev.Type == agent.EventMessageUpdate &&
			ev.AssistantMessageEvent != nil &&
			ev.AssistantMessageEvent.Type == ai.EventTextDelta {
			fmt.Print(ev.AssistantMessageEvent.Delta)
		}
		if ev.Type == agent.EventAgentEnd {
			fmt.Println()
		}
		return nil
	})

	prompt := "Say hello in one short sentence."
	if len(os.Args) > 1 {
		prompt = os.Args[1]
	}
	ctx := context.Background()
	if err := a.Prompt(ctx, prompt); err != nil {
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
