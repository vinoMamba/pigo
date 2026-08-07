// Package all registers every built-in provider into an ai.Models collection.
//
// Import this package only when you want the full catalog; apps that care about
// dependency size should construct providers individually instead.
package all

import (
	"fmt"

	"github.com/vinoMamba/pigo/ai"
	"github.com/vinoMamba/pigo/ai/provider/deepseek"
	"github.com/vinoMamba/pigo/ai/provider/openai"
)

// BuiltinProviders returns freshly constructed built-in providers.
// Auth keys resolve from the environment (OPENAI_API_KEY, DEEPSEEK_API_KEY, …).
func BuiltinProviders() ([]ai.Provider, error) {
	openaiP, err := openai.New(openai.Config{
		Models: []ai.Model{openai.DefaultModel()},
	})
	if err != nil {
		return nil, fmt.Errorf("all: openai: %w", err)
	}
	deepseekP, err := deepseek.New(deepseek.Config{})
	if err != nil {
		return nil, fmt.Errorf("all: deepseek: %w", err)
	}
	return []ai.Provider{openaiP, deepseekP}, nil
}

// BuiltinModels builds a Models collection with every built-in provider registered.
// Equivalent to pi-ai's builtinModels().
func BuiltinModels() (*ai.Models, error) {
	providers, err := BuiltinProviders()
	if err != nil {
		return nil, err
	}
	opts := make([]ai.ModelsOption, 0, len(providers))
	for _, p := range providers {
		opts = append(opts, ai.WithProvider(p))
	}
	models, err := ai.NewModels(opts...)
	if err != nil {
		return nil, fmt.Errorf("all: %w", err)
	}
	return models, nil
}
