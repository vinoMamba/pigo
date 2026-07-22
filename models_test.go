package pigo

import (
	"context"
	"errors"
	"testing"
)

func testProvider(t *testing.T, id ProviderId, name string) Provider {
	t.Helper()
	stream := func(
		_ context.Context,
		model Model,
		_ Context,
		_ StreamOptions,
	) *AssistantMessageEventStream {
		output := CreateAssistantMessageEventStream()
		message := AssistantMessage{
			Api:        model.Api,
			Provider:   model.Provider,
			Model:      model.ID,
			StopReason: StopReasonStop,
		}
		if err := output.Push(AssistantMessageEvent{
			Type:    EventDone,
			Reason:  StopReasonStop,
			Message: &message,
		}); err != nil {
			panic(err)
		}
		return output
	}
	streamSimple := func(
		ctx context.Context,
		model Model,
		input Context,
		options SimpleStreamOptions,
	) *AssistantMessageEventStream {
		return stream(ctx, model, input, options.StreamOptions)
	}

	provider, err := CreateProvider(CreateProviderOptions{
		ID:   id,
		Name: name,
		Models: []Model{{
			ID:  "test-model",
			Api: ApiOpenAICompletions,
		}},
		Api: ProviderStreams{
			Stream:       stream,
			StreamSimple: streamSimple,
		},
	})
	if err != nil {
		t.Fatalf("CreateProvider() error = %v", err)
	}
	return provider
}

func TestCreateProviderAndModels(t *testing.T) {
	provider := testProvider(t, "local", "")
	if provider.Name() != "local" {
		t.Fatalf("Name() = %q", provider.Name())
	}
	if got := provider.GetModels()[0].Provider; got != "local" {
		t.Fatalf("model provider = %q", got)
	}

	models := CreateModels()
	if err := models.SetProvider(provider); err != nil {
		t.Fatalf("SetProvider() error = %v", err)
	}
	model, ok := models.GetModel("local", "test-model")
	if !ok {
		t.Fatal("GetModel() did not find test-model")
	}
	result, err := models.Complete(context.Background(), model, Context{}, StreamOptions{})
	if err != nil {
		t.Fatalf("Complete() error = %v", err)
	}
	if result.Provider != "local" || result.Model != "test-model" {
		t.Fatalf("Complete() = %+v", result)
	}
}

func TestModelsStreamSimple(t *testing.T) {
	models := CreateModels()
	if err := models.SetProvider(testProvider(t, "local", "")); err != nil {
		t.Fatalf("SetProvider() error = %v", err)
	}
	model, ok := models.GetModel("local", "test-model")
	if !ok {
		t.Fatal("GetModel() did not find test-model")
	}
	result, err := models.CompleteSimple(
		context.Background(),
		model,
		Context{},
		SimpleStreamOptions{Reasoning: ThinkingHigh},
	)
	if err != nil {
		t.Fatalf("CompleteSimple() error = %v", err)
	}
	if result.StopReason != StopReasonStop {
		t.Fatalf("CompleteSimple() = %+v", result)
	}
}

func TestModelsOrdersAndReplacesProviders(t *testing.T) {
	models := CreateModels()
	if err := models.SetProvider(testProvider(t, "z", "Z")); err != nil {
		t.Fatal(err)
	}
	if err := models.SetProvider(testProvider(t, "a", "A")); err != nil {
		t.Fatal(err)
	}
	if err := models.SetProvider(testProvider(t, "a", "Replacement")); err != nil {
		t.Fatal(err)
	}

	providers := models.GetProviders()
	if len(providers) != 2 || providers[0].ID() != "a" || providers[1].ID() != "z" {
		t.Fatalf("GetProviders() = %v", providers)
	}
	if providers[0].Name() != "Replacement" {
		t.Fatalf("replacement name = %q", providers[0].Name())
	}

	models.DeleteProvider("z")
	if _, ok := models.GetProvider("z"); ok {
		t.Fatal("DeleteProvider() did not remove z")
	}
	models.ClearProviders()
	if len(models.GetProviders()) != 0 {
		t.Fatal("ClearProviders() did not clear providers")
	}
}

func TestModelsStreamErrors(t *testing.T) {
	models := CreateModels()
	if _, err := models.Stream(
		context.Background(),
		Model{ID: "test-model", Provider: "missing"},
		Context{},
		StreamOptions{},
	); !errors.Is(err, ErrProviderNotFound) {
		t.Fatalf("Stream() error = %v, want %v", err, ErrProviderNotFound)
	}
}

func TestCreateProviderRejectsMismatchedModel(t *testing.T) {
	stream := func(context.Context, Model, Context, StreamOptions) *AssistantMessageEventStream {
		return CreateAssistantMessageEventStream()
	}
	streamSimple := func(context.Context, Model, Context, SimpleStreamOptions) *AssistantMessageEventStream {
		return CreateAssistantMessageEventStream()
	}
	_, err := CreateProvider(CreateProviderOptions{
		ID: "local",
		Models: []Model{{
			ID:       "test-model",
			Provider: "other",
		}},
		Api: ProviderStreams{
			Stream:       stream,
			StreamSimple: streamSimple,
		},
	})
	if !errors.Is(err, ErrInvalidModel) {
		t.Fatalf("CreateProvider() error = %v, want %v", err, ErrInvalidModel)
	}
}

func TestCreateProviderClonesMetadata(t *testing.T) {
	header := "original"
	off := "none"
	input := CreateProviderOptions{
		ID:      "local",
		Headers: ProviderHeaders{"x-test": &header},
		Models: []Model{{
			ID:               "test-model",
			ThinkingLevelMap: ThinkingLevelMap{ThinkingOff: &off},
			Input:            []InputModality{InputText},
		}},
		Api: ProviderStreams{
			Stream: func(context.Context, Model, Context, StreamOptions) *AssistantMessageEventStream {
				return CreateAssistantMessageEventStream()
			},
			StreamSimple: func(context.Context, Model, Context, SimpleStreamOptions) *AssistantMessageEventStream {
				return CreateAssistantMessageEventStream()
			},
		},
	}
	provider, err := CreateProvider(input)
	if err != nil {
		t.Fatal(err)
	}

	header = "changed"
	off = "changed"
	input.Models[0].Input[0] = InputImage
	if got := *provider.Headers()["x-test"]; got != "original" {
		t.Fatalf("header = %q", got)
	}
	model := provider.GetModels()[0]
	if got := *model.ThinkingLevelMap[ThinkingOff]; got != "none" {
		t.Fatalf("thinking level = %q", got)
	}
	if model.Input[0] != InputText {
		t.Fatalf("input = %q", model.Input[0])
	}
}
