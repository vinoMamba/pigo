# pigo/ai

Unified LLM API：Provider 集合、流式事件、工具调用。对应 TypeScript 包 [`@earendil-works/pi-ai`](https://github.com/earendil-works/pi/tree/main/packages/ai)。

## Installation

```bash
go get github.com/vinoMamba/pigo/ai
```

## Quick Start

对应 pi-ai README 的 Quick Start。先注册 provider，再通过 `Models` 流式调用：

```go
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

	// 注册全部内置 provider（对应 pi-ai builtinModels()）
	models, err := all.BuiltinModels()
	if err != nil {
		panic(err)
	}

	model, ok := models.FindModel("openai", "gpt-4o-mini")
	if !ok {
		panic("model not found")
	}

	// 工具参数使用 JSON Schema（对应 TypeBox）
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

	// Option 1: 流式；鉴权通过 OPENAI_API_KEY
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
		panic(err)
	}
	llmCtx.Messages = append(llmCtx.Messages, finalMessage)

	// 处理 tool calls
	for _, part := range finalMessage.Content {
		call := part.ToolCall
		if call == nil {
			continue
		}
		result := "Unknown tool"
		if call.Name == "get_time" {
			result = time.Now().UTC().Format(time.RFC1123)
		}
		llmCtx.Messages = append(llmCtx.Messages, ai.ToolResultMessage{
			Role:       "toolResult",
			ToolCallID: call.ID,
			ToolName:   call.Name,
			Content:    []ai.ContentPart{ai.TextPart(result)},
			Timestamp:  time.Now().UnixMilli(),
		})
	}

	if finalMessage.StopReason == ai.StopToolUse {
		continuation, err := models.CompleteSimple(ctx, model, llmCtx, nil)
		if err != nil {
			panic(err)
		}
		llmCtx.Messages = append(llmCtx.Messages, continuation)
		fmt.Println("After tool execution:", continuation.Content)
	}

	fmt.Printf("Total tokens: %d in, %d out\n", finalMessage.Usage.Input, finalMessage.Usage.Output)
	fmt.Printf("Cost: $%.4f\n", finalMessage.Usage.Cost.Total)

	// Option 2: 非流式
	response, err := models.CompleteSimple(ctx, model, llmCtx, nil)
	if err != nil {
		panic(err)
	}
	for _, block := range response.Content {
		if block.Text != nil {
			fmt.Println(block.Text.Text)
		} else if block.ToolCall != nil {
			args, _ := json.Marshal(block.ToolCall.Arguments)
			fmt.Printf("Tool: %s(%s)\n", block.ToolCall.Name, args)
		}
	}
}
```

可运行示例：

```bash
export OPENAI_API_KEY=...
go run ./examples/ai-quickstart
```

只用单个 provider、减小依赖时：

```go
import "github.com/vinoMamba/pigo/ai/provider/deepseek"

p, _ := deepseek.New(deepseek.Config{})
models, _ := ai.NewModels(ai.WithProvider(p))
```

## 与 pi-ai 的对应关系

| pi-ai (TS) | pigo/ai (Go) |
| --- | --- |
| `builtinModels()` | `all.BuiltinModels()` |
| `builtinProviders()` | `all.BuiltinProviders()` |
| `models.getModel(p, id)` | `models.FindModel(p, id)` |
| `models.stream` / `streamSimple` | `models.StreamSimple` |
| `models.complete` / `completeSimple` | `models.CompleteSimple` |
| `Type.Object(...)` (TypeBox) | `json.RawMessage` JSON Schema |
| `for await (const event of s)` | `for event := range s.Events()` |
| `await s.result()` | `s.Result(ctx)` |
