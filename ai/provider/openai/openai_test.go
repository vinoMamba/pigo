package openai_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/openai"
)

func TestStreamText(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/chat/completions" {
			t.Fatalf("path = %s", r.URL.Path)
		}
		if got := r.Header.Get("Authorization"); got != "Bearer test-key" {
			t.Fatalf("auth = %q", got)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeSSE(w, flusher, `{"choices":[{"delta":{"content":"hel"}}]}`)
		writeSSE(w, flusher, `{"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}]}`)
		writeSSE(w, flusher, `{"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}`)
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
	}))
	defer server.Close()

	p, err := openai.New(openai.Config{
		BaseURL: server.URL,
		APIKey:  "test-key",
		Models:  []ai.Model{openai.DefaultModel()},
	})
	if err != nil {
		t.Fatal(err)
	}
	model := p.Models()[0]
	model.BaseURL = server.URL

	ctx := context.Background()
	stream := p.Stream(ctx, model, ai.Context{
		Messages: []ai.Message{ai.NewUserMessage("hi", 1)},
	}, nil)

	msg, err := stream.Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if msg.StopReason != ai.StopNormal {
		t.Fatalf("stop = %s err=%s", msg.StopReason, msg.ErrorMessage)
	}
	if got := textOf(msg); got != "hello" {
		t.Fatalf("text = %q", got)
	}
	if msg.Usage.TotalTokens != 5 {
		t.Fatalf("usage = %+v", msg.Usage)
	}
}

func TestStreamToolCall(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		if _, ok := body["tools"]; !ok {
			t.Fatal("expected tools in request")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeSSE(w, flusher, `{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"add","arguments":"{\"a\":1"}}]}}]}`)
		writeSSE(w, flusher, `{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":",\"b\":2}"}}]},"finish_reason":"tool_calls"}]}`)
		_, _ = w.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
	}))
	defer server.Close()

	p, err := openai.New(openai.Config{
		BaseURL: server.URL,
		APIKey:  "k",
		Models:  []ai.Model{openai.DefaultModel()},
	})
	if err != nil {
		t.Fatal(err)
	}
	model := p.Models()[0]
	model.BaseURL = server.URL

	ctx := context.Background()
	stream := p.Stream(ctx, model, ai.Context{
		Messages: []ai.Message{ai.NewUserMessage("add", 1)},
		Tools: []ai.Tool{{
			Name:        "add",
			Description: "add",
			Parameters:  json.RawMessage(`{"type":"object"}`),
		}},
	}, nil)

	msg, err := stream.Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if msg.StopReason != ai.StopToolUse {
		t.Fatalf("stop = %s", msg.StopReason)
	}
	var call *ai.ToolCall
	for _, part := range msg.Content {
		if part.ToolCall != nil {
			call = part.ToolCall
		}
	}
	if call == nil || call.Name != "add" || call.ID != "call_1" {
		t.Fatalf("call = %+v", call)
	}
	if call.Arguments["a"] != float64(1) || call.Arguments["b"] != float64(2) {
		t.Fatalf("args = %#v", call.Arguments)
	}
}

func TestHTTPErrorEncodedInStream(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, `{"error":"nope"}`, http.StatusUnauthorized)
	}))
	defer server.Close()

	p, err := openai.New(openai.Config{
		BaseURL: server.URL,
		APIKey:  "k",
		Models:  []ai.Model{openai.DefaultModel()},
	})
	if err != nil {
		t.Fatal(err)
	}
	model := p.Models()[0]
	model.BaseURL = server.URL

	ctx := context.Background()
	msg, err := p.Stream(ctx, model, ai.Context{
		Messages: []ai.Message{ai.NewUserMessage("hi", 1)},
	}, nil).Result(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if msg.StopReason != ai.StopError {
		t.Fatalf("stop = %s", msg.StopReason)
	}
	if !strings.Contains(msg.ErrorMessage, "401") {
		t.Fatalf("err = %q", msg.ErrorMessage)
	}
}

func writeSSE(w http.ResponseWriter, f http.Flusher, payload string) {
	_, _ = w.Write([]byte("data: " + payload + "\n\n"))
	f.Flush()
}

func textOf(msg ai.AssistantMessage) string {
	var b strings.Builder
	for _, p := range msg.Content {
		if p.Text != nil {
			b.WriteString(p.Text.Text)
		}
	}
	return b.String()
}
