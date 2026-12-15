# Prove It — FinanceBench bake-off: SelfGraph vs vector RAG
#
#   make eval     reruns every number in the submission
#   make test     runs the test suite
#   make graph    builds the SelfGraph knowledge graph over the evaluation corpus
#   make corpus   downloads the filings and cuts the passages
#   make site     regenerates the live results site
#   make clean    removes the build artefacts
#
# On Windows, where `make` is often not installed, run the same stages with
# the cross-platform runner instead:
#   python run_eval.py            # everything
#   python run_eval.py retrieval  # retrieval only, no API key needed
#
# API keys
#   OPENROUTER_API_KEY  needed by `make eval` for the answer arm (both systems
#                       use the same model, so the key is the only secret).
#                       `make retrieval` needs no key at all: the encoder runs
#                       locally and the metric needs no language model.

PYTHON ?= python
SPLIT ?= dev
DOCS ?= 6
MODEL ?= openai/gpt-4o-mini
RESULTS ?= results

.DEFAULT_GOAL := help
.PHONY: help eval retrieval answers test corpus graph site clean

help:
	@echo "Prove It — FinanceBench bake-off"
	@echo ""
	@echo "  make eval       rerun every reported number (needs OPENROUTER_API_KEY)"
	@echo "  make retrieval  retrieval-only recall@k (no API key needed)"
	@echo "  make answers    answer arm only: same LLM, same prompt, both systems"
	@echo "  make test       run the test suite"
	@echo "  make corpus     download filings and cut passages"
	@echo "  make graph      build the SelfGraph knowledge graph"
	@echo "  make site       regenerate the live results site"
	@echo "  make clean      remove build artefacts"
	@echo ""
	@echo "Variables: SPLIT=$(SPLIT) DOCS=$(DOCS) MODEL=$(MODEL)"

# The full submission: retrieval, then the answer arm on top of it.
eval: retrieval answers site
	@echo ""
	@echo "Done. Results in $(RESULTS)/"

# Retrieval only. No API key, no cost, minutes rather than hours.
retrieval:
	$(PYTHON) -m proveit.bakeoff run --split $(SPLIT) --docs $(DOCS) \
		--output $(RESULTS)/$(SPLIT)_retrieval.json

# The answer arm: the same LLM and the same prompt answer for both systems.
answers:
	$(PYTHON) -m proveit.answer_eval --split $(SPLIT) --docs $(DOCS) \
		--model $(MODEL) --output $(RESULTS)/$(SPLIT)_answers.json

test:
	$(PYTHON) -m pytest tests/ -q --basetemp=.pytest_tmp

corpus:
	$(PYTHON) -m proveit.bakeoff prepare --split $(SPLIT)

graph:
	$(PYTHON) -m proveit.bakeoff build-graph --split $(SPLIT) --reset

site:
	$(PYTHON) _research/write_results.py
	$(PYTHON) _research/write_site.py

clean:
	rm -rf .pytest_tmp .pytest_cache
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
