.PHONY: status model probe

SHELL := /usr/bin/env bash
MODEL_NAME ?= cortex
OLLAMA_URL ?= http://localhost:11434
BASE_MODEL := $(shell awk '/^FROM/ {print $$2}' Modelfile)
MUPPETS := no strings attached

status:
	@ollama ps
	@nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

model:
	ollama pull $(BASE_MODEL)
	ollama create $(MODEL_NAME) -f Modelfile
	@ollama list | awk -v base="$(BASE_MODEL)" -v name="$(MODEL_NAME)" \
		'NR > 1 && $$1 != base && $$1 != name ":latest" {print $$1}' | xargs -r -n1 ollama rm

probe:
	@tests/tool_call_probe.sh $(MODEL_NAME) 10 $(OLLAMA_URL)
