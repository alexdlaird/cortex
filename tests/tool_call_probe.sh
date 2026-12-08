#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Probe a model's tool-calling reliability through Ollama's Anthropic-compatible /v1/messages endpoint, the same
# path Claude Code uses.
# Usage: tool_call_probe.sh [model] [iterations] [base_url]

set -u

MODEL="${1:-cortex}"
N="${2:-10}"
BASE_URL="${3:-http://cortex:11434}"

if ! command -v jq >/dev/null 2>&1; then
  echo "error: jq is required" >&2
  exit 1
fi

PROMPTS=(
  "List the files in /tmp"
  "What's in the directory /var/log?"
  "Show me the contents of /etc/hostname"
  "Read the file /proc/cpuinfo"
  "Check if /usr/bin/python3 exists"
)

SYSTEM="You are a coding agent running on the user's machine. Use the provided tools to inspect files and directories."

TOOLS='[
  {
    "name": "list_dir",
    "description": "List files in a directory",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
  },
  {
    "name": "read_file",
    "description": "Read the contents of a file",
    "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
  }
]'

echo "Probing $MODEL with $N requests against $BASE_URL ..."
echo

successes=0
total_s=0

for i in $(seq 1 "$N"); do
  prompt="${PROMPTS[$(( (i - 1) % ${#PROMPTS[@]} ))]}"
  payload=$(jq -n --arg model "$MODEL" --arg system "$SYSTEM" --arg prompt "$prompt" --argjson tools "$TOOLS" \
    '{model: $model, max_tokens: 4096, system: $system, messages: [{role: "user", content: $prompt}], tools: $tools}')
  start_s=$SECONDS
  response=$(curl -sS "$BASE_URL/v1/messages" \
    -H "Content-Type: application/json" \
    -H "anthropic-version: 2023-06-01" \
    -H "Authorization: Bearer ollama" \
    --data "$payload")
  elapsed_s=$(( SECONDS - start_s ))
  total_s=$(( total_s + elapsed_s ))

  tool_name=$(echo "$response" | jq -r '[.content[]? | select(.type == "tool_use")][0].name // empty')
  stop=$(echo "$response" | jq -r '.stop_reason // .error.message // empty')

  if [[ -n "$tool_name" ]]; then
    successes=$(( successes + 1 ))
    printf "  [%2d/%d] OK    %-40s -> %s (%ds, stop=%s)\n" "$i" "$N" "$prompt" "$tool_name" "$elapsed_s" "$stop"
  else
    text=$(echo "$response" | jq -r '[.content[]? | select(.type == "text")][0].text // ""' | head -c 80)
    printf "  [%2d/%d] MISS  %-40s -> stop=%s, text=%q\n" "$i" "$N" "$prompt" "$stop" "$text"
  fi
done

echo
echo "Result: $successes/$N tool calls ($(( successes * 100 / N ))%), ${total_s}s total"

[[ "$successes" -eq "$N" ]]
