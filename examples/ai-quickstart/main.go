// Example mirroring @earendil-works/pi-ai README Quick Start.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"time"

	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/all"
)

func main() {
	ctx := context.Background()

	// A Models collection with every built-in provider registered.
	models, err := all.BuiltinModels()
	if err != nil {
		fail(err)
	}

	model, ok := models.FindModel("deepseek", "deepseek-v4-flash")
	if !ok {
		fail(fmt.Errorf("model not found"))
	}

	tools := []ai.Tool{{
		Name:        "get_time",
		Description: "Get the current time",
		Parameters: json.RawMessage(`{
			"type": "object",
			"properties": {
				"timezone": {
					"type": "string",
					"description": "Optional timezone (e.g., America/New_York)"
				}
			}
		}`),
	}}

	llmCtx := ai.Context{
		SystemPrompt: "You are a helpful assistant.",
		Messages: []ai.Message{
			ai.NewUserMessage("What time is it?", time.Now().UnixMilli()),
		},
		Tools: tools,
	}

	// Option 1: Streaming with all event types.
	// Auth resolves via OPENAI_API_KEY (picked up by the openai provider).
	s := models.StreamSimple(ctx, model, llmCtx, nil)
	for event := range s.Events() {
		switch event.Type {
		case ai.EventStart:
			if event.Partial != nil {
				fmt.Printf("Starting with %s\n", event.Partial.Model)
			}
		case ai.EventTextStart:
			fmt.Println("\n[Text started]")
		case ai.EventTextDelta:
			fmt.Print(event.Delta)
		case ai.EventTextEnd:
			fmt.Println("\n[Text ended]")
		case ai.EventThinkingStart:
			fmt.Println("[Model is thinking...]")
		case ai.EventThinkingDelta:
			fmt.Print(event.Delta)
		case ai.EventThinkingEnd:
			fmt.Println("[Thinking complete]")
		case ai.EventToolCallStart:
			fmt.Printf("\n[Tool call started: index %d]\n", event.ContentIndex)
		case ai.EventToolCallDelta:
			if event.Partial != nil && event.ContentIndex < len(event.Partial.Content) {
				part := event.Partial.Content[event.ContentIndex]
				if part.ToolCall != nil {
					fmt.Printf("[Streaming args for %s]\n", part.ToolCall.Name)
				}
			}
		case ai.EventToolCallEnd:
			if event.ToolCall != nil {
				fmt.Printf("\nTool called: %s\n", event.ToolCall.Name)
				args, _ := json.Marshal(event.ToolCall.Arguments)
				fmt.Printf("Arguments: %s\n", args)
			}
		case ai.EventDone:
			fmt.Printf("\nFinished: %s\n", event.Reason)
		case ai.EventError:
			if event.Error != nil {
				fmt.Fprintf(os.Stderr, "Error: %s\n", event.Error.ErrorMessage)
			}
		}
	}

	finalMessage, err := s.Result(ctx)
	if err != nil {
		fail(err)
	}
	llmCtx.Messages = append(llmCtx.Messages, finalMessage)

	// Handle tool calls if any
	for _, part := range finalMessage.Content {
		call := part.ToolCall
		if call == nil {
			continue
		}
		result := "Unknown tool"
		if call.Name == "get_time" {
			tz := "UTC"
			if v, ok := call.Arguments["timezone"].(string); ok && v != "" {
				tz = v
			}
			loc, err := time.LoadLocation(tz)
			if err != nil {
				loc = time.UTC
			}
			result = time.Now().In(loc).Format(time.RFC1123)
		}
		llmCtx.Messages = append(llmCtx.Messages, ai.ToolResultMessage{
			Role:       "toolResult",
			ToolCallID: call.ID,
			ToolName:   call.Name,
			Content:    []ai.ContentPart{ai.TextPart(result)},
			IsError:    false,
			Timestamp:  time.Now().UnixMilli(),
		})
	}

	// Continue if there were tool calls
	if finalMessage.StopReason == ai.StopToolUse {
		continuation, err := models.CompleteSimple(ctx, model, llmCtx, nil)
		if err != nil {
			fail(err)
		}
		llmCtx.Messages = append(llmCtx.Messages, continuation)
		fmt.Println("After tool execution:")
		printContent(continuation)
	}

	fmt.Printf("Total tokens: %d in, %d out\n", finalMessage.Usage.Input, finalMessage.Usage.Output)
	fmt.Printf("Cost: $%.4f\n", finalMessage.Usage.Cost.Total)

	// Option 2: Get complete response without streaming
	response, err := models.CompleteSimple(ctx, model, llmCtx, nil)
	if err != nil {
		fail(err)
	}
	printContent(response)
}

func printContent(msg ai.AssistantMessage) {
	for _, block := range msg.Content {
		switch {
		case block.Text != nil:
			fmt.Println(block.Text.Text)
		case block.ToolCall != nil:
			args, _ := json.Marshal(block.ToolCall.Arguments)
			fmt.Printf("Tool: %s(%s)\n", block.ToolCall.Name, args)
		}
	}
}

func fail(err error) {
	fmt.Fprintln(os.Stderr, err)
	os.Exit(1)
}
