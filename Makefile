PYTHON ?= python
SUBSET ?=
SEEDS ?= 0 1 2

.PHONY: setup data test lint train-tiny experiments-tiny figures api app leakage

setup:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

data:
	$(PYTHON) scripts/download_data.py --datasets csabstruct scitldr qasper scifact
	$(PYTHON) scripts/check_leakage.py --write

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

api:
	$(PYTHON) -m uvicorn papertrace.api.main:app --host 0.0.0.0 --port 8000

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py
