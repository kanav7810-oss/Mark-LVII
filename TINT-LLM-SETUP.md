# TINT LLM setup

This branch is a personal TINT fork of Mark LVII. It keeps upstream attribution
and license. Choose a text LLM in **Providers**.

## Provider options

- **Google Gemini**: enter a Gemini API key.
- **NVIDIA NIM**: enter an NVIDIA API key.
- **OpenRouter**: enter an OpenRouter API key.
- **TINT local - Qwen**: uses `http://127.0.0.1:9931/v1` and model alias
  `tint-local`. The existing local llama.cpp server must already be running.
- **Ollama, LM Studio, llama.cpp, vLLM, Jan**: enter your endpoint and model.

No provider key is included or configured by this fork. Remote providers send
requests according to that provider's configuration; keep private content on a
local model unless you choose otherwise.

## Local tool calls

For the TINT local preset, ordinary questions get no action-tool schemas.
Explicit action requests receive only matching typed tools, and the model must
return a tool call when one is offered. This does not create model training or
guarantee correct actions: the app validates tool arguments and the selected
model still determines call quality. Memory saves only on explicit request.

## License

Mark LVII upstream declares CC BY-NC 4.0. Review that license before using or
redistributing this fork, especially for commercial purposes.
