// Package openai implements an OpenAI-compatible Chat Completions provider.
package openai

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"strings"

	"github.com/vinoMamba/pigo/ai"
)

const defaultBaseURL = "https://api.openai.com/v1"

// Config configures a Provider.
type Config struct {
	// ProviderID defaults to ai.ProviderOpenAI.
	ProviderID ai.ProviderID
	// Name defaults to "OpenAI".
	Name string
	// BaseURL defaults to https://api.openai.com/v1 (no trailing slash).
	BaseURL string
	// APIKey is the default key; StreamOptions.APIKey overrides per call.
	// When empty, OPENAI_API_KEY from the environment is used.
	APIKey string
	// Models is the static catalog exposed by Models().
	Models []ai.Model
	// HTTPClient overrides the HTTP client; defaults to http.DefaultClient.
	HTTPClient *http.Client
	// Compat selects vendor-specific request/response dialect. Zero value is plain OpenAI.
	Compat Compat
}

// Provider talks to OpenAI-compatible /chat/completions endpoints.
type Provider struct {
	id         ai.ProviderID
	name       string
	baseURL    string
	apiKey     string
	models     []ai.Model
	httpClient *http.Client
	compat     Compat
}

// New builds a Provider. At least one model is required.
func New(cfg Config) (*Provider, error) {
	if len(cfg.Models) == 0 {
		return nil, fmt.Errorf("openai: at least one model is required")
	}
	id := cfg.ProviderID
	if id == "" {
		id = ai.ProviderOpenAI
	}
	name := cfg.Name
	if name == "" {
		name = "OpenAI"
	}
	base := strings.TrimRight(cfg.BaseURL, "/")
	if base == "" {
		base = defaultBaseURL
	}
	client := cfg.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}

	models := make([]ai.Model, len(cfg.Models))
	for i, m := range cfg.Models {
		if m.ID == "" {
			return nil, fmt.Errorf("openai: model[%d] id is empty", i)
		}
		if m.API == "" {
			m.API = ai.APIOpenAICompletions
		}
		if m.Provider == "" {
			m.Provider = id
		}
		if m.Name == "" {
			m.Name = m.ID
		}
		if m.BaseURL == "" {
			m.BaseURL = base
		}
		models[i] = m
	}

	apiKey := cfg.APIKey
	if apiKey == "" {
		apiKey = os.Getenv("OPENAI_API_KEY")
	}

	return &Provider{
		id:         id,
		name:       name,
		baseURL:    base,
		apiKey:     apiKey,
		models:     models,
		httpClient: client,
		compat:     cfg.Compat,
	}, nil
}

// ID implements ai.Provider.
func (p *Provider) ID() string { return string(p.id) }

// Name implements ai.Provider.
func (p *Provider) Name() string { return p.name }

// Models implements ai.Provider.
func (p *Provider) Models() []ai.Model {
	out := make([]ai.Model, len(p.models))
	copy(out, p.models)
	return out
}

// Stream implements ai.Provider.
func (p *Provider) Stream(
	ctx context.Context,
	model ai.Model,
	c ai.Context,
	opts *ai.SimpleStreamOptions,
) *ai.AssistantMessageStream {
	s := ai.NewAssistantMessageStream()
	go p.runStream(ctx, model, c, opts, s)
	return s
}

// DefaultModel returns a convenient gpt-4o-mini model descriptor.
func DefaultModel() ai.Model {
	return ai.Model{
		ID:            "gpt-4o-mini",
		Name:          "GPT-4o mini",
		API:           ai.APIOpenAICompletions,
		Provider:      ai.ProviderOpenAI,
		Reasoning:     false,
		Input:         []string{"text", "image"},
		ContextWindow: 128000,
		MaxTokens:     16384,
	}
}
