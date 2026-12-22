#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN=""
for candidate in /usr/local/bin/python3.13 /usr/local/bin/python3 /opt/homebrew/bin/python3 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v "$candidate")"
    break
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3 not found." >&2
  exit 1
fi

echo "==> Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"
if [[ ! -d ".venv" ]]; then
  "$PYTHON_BIN" -m venv .venv
fi

echo "==> Installing foundational packages (numpy) if online..."
if ! .venv/bin/python -m pip install -q -r requirements.txt; then
  echo "Note: pip install skipped/offline — Phase 1 runs 100% on Python stdlib."
fi

echo "==> Running Phase 1 unit tests..."
.venv/bin/python -m unittest discover -s tests -t . -v

cat <<'EOF'

======================================================================
Personal-AI — Phase 1 Setup Complete!
Next steps:
  1. Ensure Ollama is running:                ollama serve
  2. Pull your 3-model M3 Max lineup (~29GB): make models
  3. Inspect hardware & active routing:       .venv/bin/python -m core.cli status
  4. Test the router on any prompt:           .venv/bin/python -m core.cli route "Design a RAG evaluation study"
  5. Chat & stream locally:                   .venv/bin/python -m core.cli chat "Hello M3 Max" --stream
======================================================================
EOF
