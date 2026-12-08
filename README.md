# cortex 🤖

`cortex` is my local coding model: a stock [Qwen](https://ollama.com/library/qwen3.8) model served by
[Ollama](https://ollama.com) from an RTX 5090 melting the shelf it's on in my office closet, and driven by
[Claude Code](https://code.claude.com/docs/en/overview) through Ollama's
[Anthropic-compatible API](https://docs.ollama.com/api/anthropic-compatibility).

Project knowledge comes from the same `CLAUDE.md` files, skills, and architecture docs Claude Code reads with any
model, so swapping the base model is a one-line change.

## Prerequisites

Provision the box with [`dev-init-ai`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/init/dev-init-ai)
from my [`tools`](https://github.com/alexdlaird/alexdlaird/tree/main/tools) bootstrap. It installs the
NVIDIA driver and Ollama, tunes the Ollama daemon (flash attention, `q8_0` KV cache, one parallel slot), and runs
`make model`.

Macs and the cortex box itself get a `claude-local` shell function from the same bootstrap
([`lib/rc-claude-local.sh`](https://github.com/alexdlaird/alexdlaird/blob/main/tools/lib/rc-claude-local.sh)). It runs
Claude Code against `http://cortex:11434` with every model alias pointed at `cortex` and the context window set to
match the `Modelfile`; plain `claude` is untouched.

## Usage

On the cortex box:

```sh
# Pull the base model named in the Modelfile, (re)create cortex, and remove every other model
make model

# Tool-calling reliability probe against /v1/messages (the endpoint Claude Code uses)
make probe

# Loaded model, context size, and VRAM use
make status
```

From a Mac or the cortex box:

```sh
claude-local
claude-local -p "summarize the Makefile targets in this repo"
```

## Changing the model

The [`Modelfile`](Modelfile) is the single source of truth: its `FROM` line is the base model and `num_ctx` is the
context window. Edit it, run `make model`, then `make probe`. Claude Code [needs at least 64K](https://docs.ollama.com/integrations/claude-code) of context; size
`num_ctx` so `make status` shows the model at `100% GPU`, and keep `CLAUDE_CODE_MAX_CONTEXT_TOKENS` in
`claude-local` equal to it so Claude Code compacts before Ollama truncates.
