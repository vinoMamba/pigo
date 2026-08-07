package openai

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/vinoMamba/pigo/ai"
)

type chatRequest struct {
	Model           string         `json:"model"`
	Messages        []chatMessage  `json:"messages"`
	Stream          bool           `json:"stream"`
	Tools           []chatTool     `json:"tools,omitempty"`
	Temperature     *float64       `json:"temperature,omitempty"`
	MaxTokens       *int           `json:"max_tokens,omitempty"`
	StreamOpts      *streamOpts    `json:"stream_options,omitempty"`
	Thinking        *thinkingParam `json:"thinking,omitempty"`
	ReasoningEffort string         `json:"reasoning_effort,omitempty"`
}

type thinkingParam struct {
	Type string `json:"type"` // "enabled" | "disabled"
}

type streamOpts struct {
	IncludeUsage bool `json:"include_usage"`
}

type chatMessage struct {
	Role             string         `json:"role"`
	Content          any            `json:"content,omitempty"`
	ToolCalls        []chatToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string         `json:"tool_call_id,omitempty"`
	Name             string         `json:"name,omitempty"`
	ReasoningContent *string        `json:"reasoning_content,omitempty"`
}

type chatContentPart struct {
	Type     string        `json:"type"`
	Text     string        `json:"text,omitempty"`
	ImageURL *chatImageURL `json:"image_url,omitempty"`
}

type chatImageURL struct {
	URL string `json:"url"`
}

type chatTool struct {
	Type     string        `json:"type"`
	Function chatToolFnDef `json:"function"`
}

type chatToolFnDef struct {
	Name        string          `json:"name"`
	Description string          `json:"description,omitempty"`
	Parameters  json.RawMessage `json:"parameters,omitempty"`
}

type chatToolCall struct {
	ID       string     `json:"id"`
	Type     string     `json:"type"`
	Function chatToolFn `json:"function"`
}

type chatToolFn struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

func buildRequest(
	model ai.Model,
	c ai.Context,
	opts *ai.SimpleStreamOptions,
	compat Compat,
) (chatRequest, error) {
	msgs, err := convertMessages(c, model, compat)
	if err != nil {
		return chatRequest{}, err
	}
	req := chatRequest{
		Model:      model.ID,
		Messages:   msgs,
		Stream:     true,
		StreamOpts: &streamOpts{IncludeUsage: true},
	}
	if opts != nil {
		req.Temperature = opts.Temperature
		req.MaxTokens = opts.MaxTokens
	}
	applyThinking(&req, model, opts, compat)
	if len(c.Tools) > 0 {
		req.Tools = make([]chatTool, 0, len(c.Tools))
		for _, t := range c.Tools {
			params := t.Parameters
			if len(params) == 0 {
				params = json.RawMessage(`{"type":"object","properties":{}}`)
			}
			req.Tools = append(req.Tools, chatTool{
				Type: "function",
				Function: chatToolFnDef{
					Name:        t.Name,
					Description: t.Description,
					Parameters:  params,
				},
			})
		}
	}
	return req, nil
}

func applyThinking(req *chatRequest, model ai.Model, opts *ai.SimpleStreamOptions, compat Compat) {
	if compat.ThinkingFormat != "deepseek" || !model.Reasoning {
		return
	}
	enabled := opts != nil && opts.Reasoning != "" && opts.Reasoning != ai.ThinkingOff
	if enabled {
		req.Thinking = &thinkingParam{Type: "enabled"}
		req.ReasoningEffort = string(opts.Reasoning)
		return
	}
	req.Thinking = &thinkingParam{Type: "disabled"}
}

func convertMessages(c ai.Context, model ai.Model, compat Compat) ([]chatMessage, error) {
	out := make([]chatMessage, 0, len(c.Messages)+1)
	if c.SystemPrompt != "" {
		out = append(out, chatMessage{Role: "system", Content: c.SystemPrompt})
	}
	for _, msg := range c.Messages {
		converted, err := convertMessage(msg, model, compat)
		if err != nil {
			return nil, err
		}
		out = append(out, converted...)
	}
	return out, nil
}

func convertMessage(msg ai.Message, model ai.Model, compat Compat) ([]chatMessage, error) {
	switch m := msg.(type) {
	case ai.UserMessage:
		content, err := userContent(m.Content)
		if err != nil {
			return nil, err
		}
		return []chatMessage{{Role: "user", Content: content}}, nil

	case ai.AssistantMessage:
		text := joinText(m.Content)
		var toolCalls []chatToolCall
		for _, part := range m.Content {
			if part.ToolCall == nil {
				continue
			}
			args, err := json.Marshal(part.ToolCall.Arguments)
			if err != nil {
				return nil, fmt.Errorf("openai: marshal tool args: %w", err)
			}
			toolCalls = append(toolCalls, chatToolCall{
				ID:   part.ToolCall.ID,
				Type: "function",
				Function: chatToolFn{
					Name:      part.ToolCall.Name,
					Arguments: string(args),
				},
			})
		}
		cm := chatMessage{Role: "assistant"}
		if text != "" {
			cm.Content = text
		}
		if len(toolCalls) > 0 {
			cm.ToolCalls = toolCalls
		}
		if cm.Content == nil && len(cm.ToolCalls) == 0 {
			cm.Content = ""
		}
		if thinking := joinThinking(m.Content); thinking != "" {
			cm.ReasoningContent = &thinking
		} else if compat.RequiresReasoningContent && model.Reasoning {
			empty := ""
			cm.ReasoningContent = &empty
		}
		return []chatMessage{cm}, nil

	case ai.ToolResultMessage:
		return []chatMessage{{
			Role:       "tool",
			ToolCallID: m.ToolCallID,
			Name:       m.ToolName,
			Content:    joinText(m.Content),
		}}, nil

	default:
		return nil, fmt.Errorf("openai: unsupported message type %T", msg)
	}
}

func userContent(parts []ai.ContentPart) (any, error) {
	if len(parts) == 1 && parts[0].Text != nil {
		return parts[0].Text.Text, nil
	}
	out := make([]chatContentPart, 0, len(parts))
	for _, p := range parts {
		switch {
		case p.Text != nil:
			out = append(out, chatContentPart{Type: "text", Text: p.Text.Text})
		case p.Image != nil:
			url := "data:" + p.Image.MIMEType + ";base64," + p.Image.Data
			out = append(out, chatContentPart{
				Type:     "image_url",
				ImageURL: &chatImageURL{URL: url},
			})
		}
	}
	if len(out) == 0 {
		return "", nil
	}
	return out, nil
}

func joinText(parts []ai.ContentPart) string {
	var b strings.Builder
	for _, p := range parts {
		if p.Text != nil {
			b.WriteString(p.Text.Text)
		}
	}
	return b.String()
}

func joinThinking(parts []ai.ContentPart) string {
	var b strings.Builder
	for _, p := range parts {
		if p.Thinking != nil {
			if b.Len() > 0 {
				b.WriteByte('\n')
			}
			b.WriteString(p.Thinking.Thinking)
		}
	}
	return b.String()
}
