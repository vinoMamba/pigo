package agent

import "github.com/vinoMamba/pigo/ai"

func defaultConvertToLLM(messages []AgentMessage) []ai.Message {
	out := make([]ai.Message, 0, len(messages))
	for _, m := range messages {
		switch m.(type) {
		case ai.UserMessage, ai.AssistantMessage, ai.ToolResultMessage:
			out = append(out, m)
		}
	}
	return out
}
