package openai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/vinoMamba/pigo/ai"
)

func (p *Provider) runStream(
	ctx context.Context,
	model ai.Model,
	c ai.Context,
	opts *ai.SimpleStreamOptions,
	s *ai.AssistantMessageStream,
) {
	output := ai.AssistantMessage{
		Role:       "assistant",
		API:        model.API,
		Provider:   model.Provider,
		Model:      model.ID,
		Usage:      ai.EmptyUsage(),
		StopReason: ai.StopPending,
		Timestamp:  time.Now().UnixMilli(),
	}

	fail := func(reason ai.StopReason, msg string) {
		output.StopReason = reason
		output.ErrorMessage = msg
		partial := output
		s.Push(ai.AssistantMessageEvent{Type: ai.EventStart, Partial: &partial})
		s.Push(ai.AssistantMessageEvent{Type: ai.EventError, Reason: reason, Error: &output})
		s.End(&output)
	}

	apiKey := p.apiKey
	if opts != nil && opts.APIKey != "" {
		apiKey = opts.APIKey
	}
	if apiKey == "" {
		fail(ai.StopError, "openai: api key is required")
		return
	}

	reqBody, err := buildRequest(model, c, opts, p.compat)
	if err != nil {
		fail(ai.StopError, err.Error())
		return
	}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		fail(ai.StopError, err.Error())
		return
	}

	base := model.BaseURL
	if base == "" {
		base = p.baseURL
	}
	httpReq, err := http.NewRequestWithContext(
		ctx, http.MethodPost, base+"/chat/completions", bytes.NewReader(payload),
	)
	if err != nil {
		fail(ai.StopError, err.Error())
		return
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Authorization", "Bearer "+apiKey)
	httpReq.Header.Set("Accept", "text/event-stream")

	resp, err := p.httpClient.Do(httpReq)
	if err != nil {
		reason := ai.StopError
		if ctx.Err() != nil {
			reason = ai.StopAborted
		}
		fail(reason, err.Error())
		return
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		fail(ai.StopError, fmt.Sprintf("openai: http %d: %s", resp.StatusCode, strings.TrimSpace(string(body))))
		return
	}

	partial := output
	s.Push(ai.AssistantMessageEvent{Type: ai.EventStart, Partial: &partial})

	if err := consumeSSE(ctx, resp.Body, &output, s); err != nil {
		if ctx.Err() != nil {
			fail(ai.StopAborted, ctx.Err().Error())
			return
		}
		fail(ai.StopError, err.Error())
		return
	}

	s.Push(ai.AssistantMessageEvent{Type: ai.EventDone, Reason: output.StopReason, Message: &output})
	s.End(&output)
}

func consumeSSE(
	ctx context.Context,
	body io.Reader,
	output *ai.AssistantMessage,
	s *ai.AssistantMessageStream,
) error {
	textIndex := -1
	thinkingIndex := -1
	tools := map[int]*toolCallBuf{}
	var finishReason string

	scanner := bufio.NewScanner(body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		line := scanner.Text()
		if line == "" || strings.HasPrefix(line, ":") || !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "[DONE]" {
			break
		}
		var chunk chatChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		applyUsage(output, chunk.Usage)
		if len(chunk.Choices) == 0 {
			continue
		}
		choice := chunk.Choices[0]
		if choice.FinishReason != nil && *choice.FinishReason != "" {
			finishReason = *choice.FinishReason
		}
		if reason := reasoningDelta(choice.Delta); reason != "" {
			thinkingIndex = appendThinkingDelta(output, s, thinkingIndex, reason)
		}
		if choice.Delta.Content != nil && *choice.Delta.Content != "" {
			textIndex = appendTextDelta(output, s, textIndex, *choice.Delta.Content)
		}
		for _, tc := range choice.Delta.ToolCalls {
			appendToolDelta(output, s, tools, tc)
		}
	}
	if err := scanner.Err(); err != nil {
		return err
	}

	if thinkingIndex >= 0 {
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventThinkingEnd, ContentIndex: thinkingIndex,
			Content: output.Content[thinkingIndex].Thinking.Thinking, Partial: &snap,
		})
	}
	if textIndex >= 0 {
		snap := *output
		s.Push(ai.AssistantMessageEvent{
			Type: ai.EventTextEnd, ContentIndex: textIndex,
			Content: output.Content[textIndex].Text.Text, Partial: &snap,
		})
	}
	finalizeTools(output, s, tools)

	output.StopReason = mapFinishReason(finishReason)
	if output.StopReason == ai.StopToolUse && !hasToolCall(*output) {
		output.StopReason = ai.StopNormal
	}
	return nil
}
