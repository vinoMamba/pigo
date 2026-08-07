// Package deepseek provides a DeepSeek OpenAI-compatible Chat Completions provider.
package deepseek

import (
	"fmt"
	"net/http"
	"os"

	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/openai"
)

const defaultBaseURL = "https://api.deepseek.com"

// Config configures a DeepSeek provider.
type Config struct {
	// BaseURL defaults to https://api.deepseek.com.
	BaseURL string
	// APIKey defaults to DEEPSEEK_API_KEY from the environment when empty.
	APIKey string
	// Models defaults to DefaultModels() when empty.
	Models []ai.Model
	// HTTPClient overrides the HTTP client.
	HTTPClient *http.Client
}

// New builds a DeepSeek provider backed by the OpenAI-compatible transport.
func New(cfg Config) (*openai.Provider, error) {
	apiKey := cfg.APIKey
	if apiKey == "" {
		apiKey = os.Getenv("DEEPSEEK_API_KEY")
	}
	models := cfg.Models
	if len(models) == 0 {
		models = DefaultModels()
	}
	base := cfg.BaseURL
	if base == "" {
		base = defaultBaseURL
	}
	p, err := openai.New(openai.Config{
		ProviderID: ai.ProviderDeepSeek,
		Name:       "DeepSeek",
		BaseURL:    base,
		APIKey:     apiKey,
		Models:     models,
		HTTPClient: cfg.HTTPClient,
		Compat:     openai.CompatDeepSeek(),
	})
	if err != nil {
		return nil, fmt.Errorf("deepseek: %w", err)
	}
	return p, nil
}

// DefaultModel returns deepseek-v4-flash.
func DefaultModel() ai.Model {
	return DefaultModels()[0]
}

// DefaultModels returns the current DeepSeek public model catalog.
func DefaultModels() []ai.Model {
	return []ai.Model{
		{
			ID:            "deepseek-v4-flash",
			Name:          "DeepSeek V4 Flash",
			API:           ai.APIOpenAICompletions,
			Provider:      ai.ProviderDeepSeek,
			Reasoning:     true,
			Input:         []string{"text"},
			ContextWindow: 128000,
			MaxTokens:     8192,
		},
		{
			ID:            "deepseek-v4-pro",
			Name:          "DeepSeek V4 Pro",
			API:           ai.APIOpenAICompletions,
			Provider:      ai.ProviderDeepSeek,
			Reasoning:     true,
			Input:         []string{"text"},
			ContextWindow: 128000,
			MaxTokens:     8192,
		},
	}
}
