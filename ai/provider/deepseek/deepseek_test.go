package deepseek_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/deepseek"
)

func TestNewDefaults(t *testing.T) {
	p, err := deepseek.New(deepseek.Config{APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	if p.ID() != string(ai.ProviderDeepSeek) {
		t.Fatalf("id = %s", p.ID())
	}
	models := p.Models()
	if len(models) != 2 {
		t.Fatalf("models = %d", len(models))
	}
	if models[0].ID != "deepseek-v4-flash" || !models[0].Reasoning {
		t.Fatalf("flash = %+v", models[0])
	}
	if models[1].ID != "deepseek-v4-pro" {
		t.Fatalf("pro = %+v", models[1])
	}
}

func TestThinkingRequestAndReasoningStream(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Fatalf("path = %s", r.URL.Path)
		}
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, &gotBody); err != nil {
			t.Fatal(err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeSSE(w, flusher, `{"choices":[{"delta":{"reasoning_content":"think"}}]}`)
		writeSSE(w, flusher, `{"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}`)
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
	}))
	defer server.Close()

	p, err := deepseek.New(deepseek.Config{
		BaseURL: server.URL,
		APIKey:  "test-key",
	})
	if err != nil {
		t.Fatal(err)
	}
	model := p.Models()[0]
	model.BaseURL = server.URL

	ctx := context.Background()
	stream := p.Stream(ctx, model, ai.Context{
		Messages: []ai.Message{ai.NewUserMessage("hi", 1)},
	}, &ai.SimpleStreamOptions{Reasoning: ai.ThinkingHigh})

	msg, err := stream.Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if msg.StopReason != ai.StopNormal {
		t.Fatalf("stop = %s err=%s", msg.StopReason, msg.ErrorMessage)
	}

	thinking, ok := gotBody["thinking"].(map[string]any)
	if !ok || thinking["type"] != "enabled" {
		t.Fatalf("thinking = %#v", gotBody["thinking"])
	}
	if gotBody["reasoning_effort"] != "high" {
		t.Fatalf("effort = %#v", gotBody["reasoning_effort"])
	}

	var gotThinking, gotText string
	for _, part := range msg.Content {
		if part.Thinking != nil {
			gotThinking += part.Thinking.Thinking
		}
		if part.Text != nil {
			gotText += part.Text.Text
		}
	}
	if gotThinking != "think" || gotText != "hi" {
		t.Fatalf("thinking=%q text=%q", gotThinking, gotText)
	}
}

func TestReplayAssistantIncludesReasoningContent(t *testing.T) {
	var gotBody map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		raw, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(raw, &gotBody)
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeSSE(w, flusher, `{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}`)
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
	}))
	defer server.Close()

	p, err := deepseek.New(deepseek.Config{BaseURL: server.URL, APIKey: "k"})
	if err != nil {
		t.Fatal(err)
	}
	model := p.Models()[0]
	model.BaseURL = server.URL

	prev := ai.AssistantMessage{
		Role:       "assistant",
		Content:    []ai.ContentPart{ai.TextPart("prev")},
		API:        model.API,
		Provider:   model.Provider,
		Model:      model.ID,
		StopReason: ai.StopNormal,
	}
	ctx := context.Background()
	_, err = p.Stream(ctx, model, ai.Context{
		Messages: []ai.Message{
			ai.NewUserMessage("one", 1),
			prev,
			ai.NewUserMessage("two", 2),
		},
	}, nil).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}

	msgs, ok := gotBody["messages"].([]any)
	if !ok || len(msgs) < 2 {
		t.Fatalf("messages = %#v", gotBody["messages"])
	}
	var assistant map[string]any
	for _, m := range msgs {
		mm, _ := m.(map[string]any)
		if mm["role"] == "assistant" {
			assistant = mm
			break
		}
	}
	if assistant == nil {
		t.Fatal("missing assistant message")
	}
	if _, ok := assistant["reasoning_content"]; !ok {
		t.Fatalf("assistant missing reasoning_content: %#v", assistant)
	}
	// thinking disabled when Reasoning is off/empty
	thinking, _ := gotBody["thinking"].(map[string]any)
	if thinking["type"] != "disabled" {
		t.Fatalf("thinking = %#v", gotBody["thinking"])
	}
}

func writeSSE(w http.ResponseWriter, f http.Flusher, payload string) {
	_, _ = w.Write([]byte("data: " + payload + "\n\n"))
	f.Flush()
}

func TestDefaultModelID(t *testing.T) {
	if !strings.HasPrefix(deepseek.DefaultModel().ID, "deepseek-v4") {
		t.Fatalf("unexpected default model %s", deepseek.DefaultModel().ID)
	}
}
