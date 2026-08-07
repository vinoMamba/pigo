package ai

import (
	"context"
	"time"
)

const (
	FauxProviderID ProviderID = "faux"
	FauxModelID               = "faux-echo"
)

// FauxProvider is a test/local provider that echoes the last user text.
type FauxProvider struct {
	Reply string // if empty, echoes last user text
}

// ID implements Provider.
func (FauxProvider) ID() string { return string(FauxProviderID) }

// Name implements Provider.
func (FauxProvider) Name() string { return "Faux" }

// Models implements Provider.
func (FauxProvider) Models() []Model {
	return []Model{{
		ID:            FauxModelID,
		Name:          "Faux Echo",
		API:           "faux",
		Provider:      FauxProviderID,
		Reasoning:     false,
		Input:         []string{"text"},
		ContextWindow: 8192,
		MaxTokens:     1024,
	}}
}

// Stream implements Provider.
func (p FauxProvider) Stream(
	ctx context.Context,
	model Model,
	c Context,
	_ *SimpleStreamOptions,
) *AssistantMessageStream {
	s := NewAssistantMessageStream()
	go func() {
		text := p.Reply
		if text == "" {
			text = lastUserText(c)
			if text == "" {
				text = "(empty)"
			}
		}

		msg := AssistantMessage{
			Role:       "assistant",
			Content:    []ContentPart{TextPart(text)},
			API:        model.API,
			Provider:   model.Provider,
			Model:      model.ID,
			Usage:      Usage{Input: 1, Output: 1, TotalTokens: 2},
			StopReason: StopNormal,
			Timestamp:  time.Now().UnixMilli(),
		}
		partial := msg
		partial.Content = nil
		partial.StopReason = StopPending

		select {
		case <-ctx.Done():
			aborted := msg
			aborted.StopReason = StopAborted
			aborted.ErrorMessage = ctx.Err().Error()
			aborted.Content = nil
			s.Push(AssistantMessageEvent{Type: EventError, Reason: StopAborted, Error: &aborted})
			s.End(&aborted)
			return
		default:
		}

		s.Push(AssistantMessageEvent{Type: EventStart, Partial: &partial})
		s.Push(AssistantMessageEvent{Type: EventTextStart, ContentIndex: 0, Partial: &partial})
		s.Push(AssistantMessageEvent{
			Type: EventTextDelta, ContentIndex: 0, Delta: text, Partial: &msg,
		})
		s.Push(AssistantMessageEvent{
			Type: EventTextEnd, ContentIndex: 0, Content: text, Partial: &msg,
		})
		s.Push(AssistantMessageEvent{Type: EventDone, Reason: StopNormal, Message: &msg})
		s.End(&msg)
	}()
	return s
}

func lastUserText(c Context) string {
	for i := len(c.Messages) - 1; i >= 0; i-- {
		u, ok := c.Messages[i].(UserMessage)
		if !ok {
			continue
		}
		for _, part := range u.Content {
			if part.Text != nil {
				return part.Text.Text
			}
		}
	}
	return ""
}
