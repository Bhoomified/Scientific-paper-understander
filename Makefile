PYTHON ?= python
SUBSET ?=
SEEDS ?= 0 1 2
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: setup data test lint train-tiny experiments-tiny figures notebook api app demo demo-setup samples web-install web-dev web-build web-test web-lint e2e leakage

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) scripts/download_data.py --datasets csabstruct scitldr qasper scifact
	$(PYTHON) scripts/check_leakage.py --write

samples:
	$(PYTHON) scripts/download_samples.py

leakage:
	$(PYTHON) scripts/check_leakage.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .

train-tiny:
	$(PYTHON) -m papertrace.roles.train --config configs/m1_tiny.yaml $(if $(SUBSET),--subset $(SUBSET))
	$(PYTHON) -m papertrace.retrieval.train --config configs/m2_tiny.yaml $(if $(SUBSET),--subset $(SUBSET))
	$(PYTHON) -m papertrace.verification.train --config configs/m4_tiny.yaml $(if $(SUBSET),--subset $(SUBSET))
	$(PYTHON) -m papertrace.retrieval.fit_prior --m1 checkpoints/m1_tiny --m2 checkpoints/m2_tiny $(if $(SUBSET),--subset $(SUBSET))
	$(PYTHON) -m papertrace.verification.calibrate --config configs/m4_tiny.yaml $(if $(SUBSET),--subset $(SUBSET))

experiments-tiny:
	$(PYTHON) scripts/run_experiments.py --seeds $(SEEDS) $(if $(SUBSET),--subset $(SUBSET))

figures:
	$(PYTHON) scripts/make_figures.py

notebook:
	$(PYTHON) scripts/run_notebook.py notebooks/m1_role_classifier_review.ipynb

api:
	$(PYTHON) -m uvicorn papertrace.api.main:app --host $(HOST) --port $(PORT)

web-install:
	cd web && npm ci

web-dev:
	cd web && npm run dev

web-build:
	cd web && npm run build

web-test:
	cd web && npm run test

web-lint:
	cd web && npm run lint

e2e:
	cd web && npx playwright test

demo-setup:
	$(PYTHON) scripts/demo_setup.py $(if $(SUBSET),--subset $(SUBSET))

demo: demo-setup web-build
	@echo "PaperTrace is starting on http://$(HOST):$(PORT)"
	$(PYTHON) -m uvicorn papertrace.api.main:app --host $(HOST) --port $(PORT)

app: demo
