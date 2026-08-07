package ai

import (
	"context"
	"fmt"
	"sync"
)

// Provider is a concrete LLM runtime unit: auth, catalog, and stream.
type Provider interface {
	ID() string
	Name() string
	Models() []Model
	Stream(ctx context.Context, model Model, c Context, opts *SimpleStreamOptions) *AssistantMessageStream
}

// Models is a multi-provider collection used by apps and agent loops.
type Models struct {
	mu        sync.RWMutex
	providers map[string]Provider
}

// ModelsOption configures NewModels.
type ModelsOption func(*Models) error

// WithProvider registers a provider at construction time.
func WithProvider(p Provider) ModelsOption {
	return func(m *Models) error {
		if p == nil {
			return fmt.Errorf("ai: provider is nil")
		}
		id := p.ID()
		if id == "" {
			return fmt.Errorf("ai: provider id is empty")
		}
		if _, exists := m.providers[id]; exists {
			return fmt.Errorf("ai: provider %q already registered", id)
		}
		m.providers[id] = p
		return nil
	}
}

// NewModels builds a Models collection.
func NewModels(opts ...ModelsOption) (*Models, error) {
	m := &Models{providers: make(map[string]Provider)}
	for _, opt := range opts {
		if err := opt(m); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// Register adds or replaces a provider.
func (m *Models) Register(p Provider) error {
	if p == nil {
		return fmt.Errorf("ai: provider is nil")
	}
	id := p.ID()
	if id == "" {
		return fmt.Errorf("ai: provider id is empty")
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.providers[id] = p
	return nil
}

// Provider returns a registered provider by id.
func (m *Models) Provider(id string) (Provider, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	p, ok := m.providers[id]
	return p, ok
}

// AllModels lists models from every registered provider.
func (m *Models) AllModels() []Model {
	m.mu.RLock()
	defer m.mu.RUnlock()
	var out []Model
	for _, p := range m.providers {
		out = append(out, p.Models()...)
	}
	return out
}

// FindModel looks up a model by provider and model id.
func (m *Models) FindModel(providerID, modelID string) (Model, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	p, ok := m.providers[providerID]
	if !ok {
		return Model{}, false
	}
	for _, model := range p.Models() {
		if model.ID == modelID {
			return model, true
		}
	}
	return Model{}, false
}

// StreamSimple streams via the model's provider. Failures are encoded in-stream.
func (m *Models) StreamSimple(
	ctx context.Context,
	model Model,
	c Context,
	opts *SimpleStreamOptions,
) *AssistantMessageStream {
	m.mu.RLock()
	p, ok := m.providers[string(model.Provider)]
	m.mu.RUnlock()
	if !ok {
		return errorStream(model, fmt.Sprintf("unknown provider %q", model.Provider))
	}
	return p.Stream(ctx, model, c, opts)
}

// AsStreamFn adapts Models.StreamSimple to the StreamFn contract.
func (m *Models) AsStreamFn() StreamFn {
	return m.StreamSimple
}

// CompleteSimple streams a request and returns the final assistant message.
func (m *Models) CompleteSimple(
	ctx context.Context,
	model Model,
	c Context,
	opts *SimpleStreamOptions,
) (AssistantMessage, error) {
	stream := m.StreamSimple(ctx, model, c, opts)
	// Drain events so the producer is not stalled; Result waits for End.
	go func() {
		for range stream.Events() {
		}
	}()
	return stream.Result(ctx)
}

func errorStream(model Model, msg string) *AssistantMessageStream {
	s := NewAssistantMessageStream()
	errMsg := AssistantMessage{
		Role:         "assistant",
		Content:      nil,
		API:          model.API,
		Provider:     model.Provider,
		Model:        model.ID,
		Usage:        EmptyUsage(),
		StopReason:   StopError,
		ErrorMessage: msg,
	}
	partial := errMsg
	s.Push(AssistantMessageEvent{Type: EventStart, Partial: &partial})
	s.Push(AssistantMessageEvent{Type: EventError, Reason: StopError, Error: &errMsg})
	s.End(&errMsg)
	return s
}
