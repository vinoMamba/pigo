package pigo

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
)

var (
	ErrInvalidProvider  = errors.New("pigo: provider is invalid")
	ErrProviderNotFound = errors.New("pigo: provider not found")
	ErrInvalidModel     = errors.New("pigo: model is invalid")
)

type Provider interface {
	ID() ProviderId
	Name() string
	BaseURL() string
	Headers() ProviderHeaders
	GetModels() []Model
	Stream(ctx context.Context, model Model, input Context, options StreamOptions) *AssistantMessageEventStream
	StreamSimple(
		ctx context.Context,
		model Model,
		input Context,
		options SimpleStreamOptions,
	) *AssistantMessageEventStream
}

type ProviderStreams struct {
	Stream       StreamFunction
	StreamSimple SimpleStreamFunction
}

type CreateProviderOptions struct {
	ID      ProviderId
	Name    string
	BaseURL string
	Headers ProviderHeaders
	Models  []Model
	Api     ProviderStreams
}

type providerImpl struct {
	id      ProviderId
	name    string
	baseURL string
	headers ProviderHeaders
	models  []Model
	api     ProviderStreams
}

func CreateProvider(input CreateProviderOptions) (Provider, error) {
	if input.ID == "" || input.Api.Stream == nil || input.Api.StreamSimple == nil {
		return nil, ErrInvalidProvider
	}

	models := cloneModels(input.Models)
	for i := range models {
		if models[i].ID == "" {
			return nil, fmt.Errorf("%w: model at index %d has no id", ErrInvalidModel, i)
		}
		if models[i].Provider == "" {
			models[i].Provider = input.ID
		}
		if models[i].Provider != input.ID {
			return nil, fmt.Errorf(
				"%w: model %q belongs to provider %q, not %q",
				ErrInvalidModel,
				models[i].ID,
				models[i].Provider,
				input.ID,
			)
		}
	}

	name := input.Name
	if name == "" {
		name = string(input.ID)
	}
	return &providerImpl{
		id:      input.ID,
		name:    name,
		baseURL: input.BaseURL,
		headers: cloneProviderHeaders(input.Headers),
		models:  models,
		api:     input.Api,
	}, nil
}

func (p *providerImpl) ID() ProviderId {
	return p.id
}

func (p *providerImpl) Name() string {
	return p.name
}

func (p *providerImpl) BaseURL() string {
	return p.baseURL
}

func (p *providerImpl) Headers() ProviderHeaders {
	return cloneProviderHeaders(p.headers)
}

func (p *providerImpl) GetModels() []Model {
	return cloneModels(p.models)
}

func (p *providerImpl) Stream(
	ctx context.Context,
	model Model,
	input Context,
	options StreamOptions,
) *AssistantMessageEventStream {
	return p.api.Stream(ctx, model, input, options)
}

func (p *providerImpl) StreamSimple(
	ctx context.Context,
	model Model,
	input Context,
	options SimpleStreamOptions,
) *AssistantMessageEventStream {
	return p.api.StreamSimple(ctx, model, input, options)
}

type Models struct {
	mu        sync.RWMutex
	providers map[ProviderId]Provider
}

func CreateModels() *Models {
	return &Models{providers: make(map[ProviderId]Provider)}
}

func (m *Models) SetProvider(provider Provider) error {
	if provider == nil || provider.ID() == "" {
		return ErrInvalidProvider
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.providers == nil {
		m.providers = make(map[ProviderId]Provider)
	}
	m.providers[provider.ID()] = provider
	return nil
}

func (m *Models) DeleteProvider(id ProviderId) {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.providers, id)
}

func (m *Models) ClearProviders() {
	m.mu.Lock()
	defer m.mu.Unlock()
	clear(m.providers)
}

func (m *Models) GetProviders() []Provider {
	m.mu.RLock()
	providers := make([]Provider, 0, len(m.providers))
	for _, provider := range m.providers {
		providers = append(providers, provider)
	}
	m.mu.RUnlock()

	sort.Slice(providers, func(i, j int) bool {
		return providers[i].ID() < providers[j].ID()
	})
	return providers
}

func (m *Models) GetProvider(id ProviderId) (Provider, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	provider, ok := m.providers[id]
	return provider, ok
}

// GetModels accepts zero or one provider ID. With no ID it returns models from
// every provider, matching pi's getModels(provider?) behavior.
func (m *Models) GetModels(providerID ...ProviderId) []Model {
	if len(providerID) > 0 {
		provider, ok := m.GetProvider(providerID[0])
		if !ok {
			return nil
		}
		return provider.GetModels()
	}

	providers := m.GetProviders()
	var models []Model
	for _, provider := range providers {
		models = append(models, provider.GetModels()...)
	}
	return models
}

func (m *Models) GetModel(providerID ProviderId, modelID string) (Model, bool) {
	for _, model := range m.GetModels(providerID) {
		if model.ID == modelID {
			return model, true
		}
	}
	return Model{}, false
}

func (m *Models) Stream(
	ctx context.Context,
	model Model,
	input Context,
	options StreamOptions,
) (*AssistantMessageEventStream, error) {
	provider, err := m.providerFor(model)
	if err != nil {
		return nil, err
	}
	stream := provider.Stream(ctx, model, input, options)
	if stream == nil {
		return nil, fmt.Errorf("%w: provider %q returned a nil stream", ErrInvalidProvider, model.Provider)
	}
	return stream, nil
}

func (m *Models) Complete(
	ctx context.Context,
	model Model,
	input Context,
	options StreamOptions,
) (AssistantMessage, error) {
	stream, err := m.Stream(ctx, model, input, options)
	if err != nil {
		return AssistantMessage{}, err
	}
	return stream.Result(ctx)
}

func (m *Models) StreamSimple(
	ctx context.Context,
	model Model,
	input Context,
	options SimpleStreamOptions,
) (*AssistantMessageEventStream, error) {
	provider, err := m.providerFor(model)
	if err != nil {
		return nil, err
	}
	stream := provider.StreamSimple(ctx, model, input, options)
	if stream == nil {
		return nil, fmt.Errorf("%w: provider %q returned a nil stream", ErrInvalidProvider, model.Provider)
	}
	return stream, nil
}

func (m *Models) CompleteSimple(
	ctx context.Context,
	model Model,
	input Context,
	options SimpleStreamOptions,
) (AssistantMessage, error) {
	stream, err := m.StreamSimple(ctx, model, input, options)
	if err != nil {
		return AssistantMessage{}, err
	}
	return stream.Result(ctx)
}

func (m *Models) providerFor(model Model) (Provider, error) {
	if model.ID == "" || model.Provider == "" {
		return nil, ErrInvalidModel
	}
	provider, ok := m.GetProvider(model.Provider)
	if !ok {
		return nil, fmt.Errorf("%w: %s", ErrProviderNotFound, model.Provider)
	}
	return provider, nil
}

func cloneModels(models []Model) []Model {
	cloned := make([]Model, len(models))
	for i, model := range models {
		cloned[i] = model
		cloned[i].Input = append([]InputModality(nil), model.Input...)
		if model.ThinkingLevelMap != nil {
			cloned[i].ThinkingLevelMap = make(ThinkingLevelMap, len(model.ThinkingLevelMap))
			for level, value := range model.ThinkingLevelMap {
				if value == nil {
					cloned[i].ThinkingLevelMap[level] = nil
					continue
				}
				copied := *value
				cloned[i].ThinkingLevelMap[level] = &copied
			}
		}
	}
	return cloned
}

func cloneProviderHeaders(headers ProviderHeaders) ProviderHeaders {
	if headers == nil {
		return nil
	}
	cloned := make(ProviderHeaders, len(headers))
	for name, value := range headers {
		if value == nil {
			cloned[name] = nil
			continue
		}
		copied := *value
		cloned[name] = &copied
	}
	return cloned
}
