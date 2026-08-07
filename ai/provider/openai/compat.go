package openai

// Compat controls OpenAI-compatible dialect differences across vendors.
type Compat struct {
	// ThinkingFormat selects how reasoning is requested.
	// Supported: "" (none), "deepseek" (thinking.type + reasoning_effort).
	ThinkingFormat string

	// RequiresReasoningContent forces reasoning_content on replayed assistant
	// messages when the model supports reasoning (DeepSeek).
	RequiresReasoningContent bool
}

// CompatDeepSeek returns DeepSeek Chat Completions compatibility flags.
func CompatDeepSeek() Compat {
	return Compat{
		ThinkingFormat:           "deepseek",
		RequiresReasoningContent: true,
	}
}
