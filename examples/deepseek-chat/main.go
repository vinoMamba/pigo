package main

import (
	"context"
	"fmt"
	"os"

	"github.com/vinoMamba/pigo/agent"
	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/deepseek"
)

func main() {
	p, err := deepseek.New(deepseek.Config{
		BaseURL: os.Getenv("DEEPSEEK_BASE_URL"),
		APIKey:  os.Getenv("DEEPSEEK_API_KEY"),
	})
	if err != nil {
		fail(err)
	}
	if os.Getenv("DEEPSEEK_API_KEY") == "" {
		fmt.Fprintln(os.Stderr, "DEEPSEEK_API_KEY is required")
		os.Exit(1)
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
		agent.WithThinkingLevel(ai.ThinkingLow),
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
	fmt.Println()
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
