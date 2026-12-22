#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OLLAMA_BIN="$(command -v ollama || echo /opt/homebrew/bin/ollama)"

if [[ ! -x "$OLLAMA_BIN" ]]; then
  echo "Error: ollama binary not found." >&2
  exit 1
fi

FREE_GIB=$(df -g / | awk 'NR==2 {print $4}')
echo "==> Available SSD space on /: ${FREE_GIB} GiB"
if (( FREE_GIB < 80 )); then
  echo "Refusing to pull models: need at least 80 GiB free headroom (have ${FREE_GIB} GiB)." >&2
  exit 1
fi

MODELS=(
  "qwen3.6:35b"
  "qwen3.5:9b"
  "qwen3-embedding:0.6b"
)

echo "==> Checking Ollama server..."
"$OLLAMA_BIN" list >/dev/null

for m in "${MODELS[@]}"; do
  echo ""
  echo "==> Pulling $m ..."
  "$OLLAMA_BIN" pull "$m"
done

echo ""
echo "==> Installed Ollama models:"
"$OLLAMA_BIN" list
echo ""
echo "Tip: Apply M3 Max 3-model co-residency settings from config/ollama.env before starting `ollama serve`:"
grep -vE '^\s*(#|$)' "$ROOT/config/ollama.env"
