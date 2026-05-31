.PHONY: install check smoke dev full clean format help

PYTHON ?= python3

help:
	@echo "Usage:"
	@echo "  make install         - pip install -r requirements.txt"
	@echo "  make check           - no-API-key preflight (tasks/suites + agent binary)"
	@echo "  make smoke           - run smoke suite (1 task)"

check:
	$(PYTHON) -m kairo_assistant_eval check
	@echo "  make dev             - run dev suite (12 tasks)"
	@echo "  make full            - run full suite (all tasks)"
	@echo "  make score RESULTS=results/<ts>  - re-score existing predictions"
	@echo "  make clean           - rm -rf results/ stale logs"
	@echo "  make format          - ruff format kairo_assistant_eval/"

install:
	$(PYTHON) -m pip install -r requirements.txt

smoke:
	$(PYTHON) -m kairo_assistant_eval run --suite smoke

dev:
	$(PYTHON) -m kairo_assistant_eval run --suite dev

full:
	$(PYTHON) -m kairo_assistant_eval run --suite full

score:
	$(PYTHON) -m kairo_assistant_eval score --results-dir $(RESULTS)

clean:
	rm -rf results/ logs/

format:
	ruff format kairo_assistant_eval/
