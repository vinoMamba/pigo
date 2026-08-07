# pigo

Go 实现的 [pi](https://github.com/earendil-works/pi) AI / Agent 核心库。

## 模块

单模块：`github.com/vinoMamba/pigo`

| 包 | Import | 对应 pi 包 | 职责 |
| --- | --- | --- | --- |
| `ai` | `github.com/vinoMamba/pigo/ai` | `@earendil-works/pi-ai` | Model / Message / Provider / Stream |
| `ai/provider/openai` | `.../ai/provider/openai` | OpenAI-compatible transport | Chat Completions SSE |
| `ai/provider/deepseek` | `.../ai/provider/deepseek` | DeepSeek | 基于 openai transport + thinking |
| `ai/provider/all` | `.../ai/provider/all` | `providers/all` | `BuiltinModels()` 注册全部内置 provider |
| `agent` | `github.com/vinoMamba/pigo/agent` | `@earendil-works/pi-agent-core` | AgentLoop + 有状态 `Agent` |

当前阶段：**Agent + Loop**（不含 Harness / Session 持久化）。

## 快速开始

完整对照 pi-ai README Quick Start 的代码见 [`ai/README.md`](./ai/README.md)，可运行示例：

```bash
export OPENAI_API_KEY=...
go run ./examples/ai-quickstart
```

Agent 封装：

```bash
go run ./examples/agent-loop          # 本地 Faux，无 Key
export OPENAI_API_KEY=... && go run ./examples/openai-chat
export DEEPSEEK_API_KEY=... && go run ./examples/deepseek-chat
```

## 设计要点

- `ai` 不依赖 `agent`
- Provider 显式注册（`ai/provider/openai`），根包无 `init()` 副作用
- LLM 失败编码进流事件（`error` / `aborted`），不靠抛错中断协议
- `Agent.Steer` / `FollowUp` 已接入 loop drain 点
- 手动构造注入；库代码不绑定 DI 框架
