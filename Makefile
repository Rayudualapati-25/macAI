.PHONY: setup models status test mcp-test ingest bench history clean

PYTHON := .venv/bin/python

setup:
	bash automation/setup_phase1.sh

models:
	bash automation/pull_models.sh

status:
	$(PYTHON) -m core.cli status

test:
	$(PYTHON) -m unittest discover -s tests -t . -v

mcp-test:
	$(PYTHON) -m core.cli mcp-test

ingest:
	$(PYTHON) -m core.cli ingest

bench:
	$(PYTHON) -m core.cli bench --trials 2

history:
	$(PYTHON) -m core.cli history --limit 20

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
