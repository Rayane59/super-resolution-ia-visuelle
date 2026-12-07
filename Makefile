PYTHON ?= python
DEVICE ?= auto

.PHONY: test data baseline cnn gan diffusion benchmark catalogue demo report

test:
	$(PYTHON) -m pytest -q

data:
	$(PYTHON) data/download_data.py

baseline:
	$(PYTHON) -m src.evaluate --scale 2 --device $(DEVICE)
	$(PYTHON) -m src.evaluate --scale 4 --device $(DEVICE)

cnn gan diffusion:
	$(PYTHON) -m src.train --config configs/$@_x2.yaml --device $(DEVICE)
	$(PYTHON) -m src.train --config configs/$@_x4.yaml --device $(DEVICE)

benchmark:
	$(PYTHON) -m src.benchmark --device $(DEVICE)

catalogue:
	$(PYTHON) -m src.hallucinations

demo:
	$(PYTHON) -m demo.app --device $(DEVICE)

report:
	$(PYTHON) report/build_pdf.py
