.PHONY: setup models ollama status dashboard test mcp-test eval ingest bench history clean

PYTHON := .venv/bin/python

setup:
	bash automation/setup_phase1.sh

models:
	bash automation/pull_models.sh

ollama:
	set -a && . config/ollama.env && set +a && exec ollama serve

status:
	$(PYTHON) -m core.cli status

dashboard:
	$(PYTHON) -m core.cli serve

test:
	$(PYTHON) -m unittest discover -s tests -t . -v

mcp-test:
	$(PYTHON) -m core.cli mcp-test

eval:
	$(PYTHON) -m core.cli eval run

ingest:
	$(PYTHON) -m core.cli ingest

bench:
	$(PYTHON) -m core.cli bench --trials 2

history:
	$(PYTHON) -m core.cli history --limit 20

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
