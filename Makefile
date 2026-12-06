PYTHON ?= python

.PHONY: install test benchmark run clean

install:
	$(PYTHON) -m pip install --no-cache-dir -r requirements.lock
	$(PYTHON) -m pip install --no-cache-dir --no-deps -e .

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

benchmark:
	PYTHONPATH=src $(PYTHON) -m yubi_valuation.cli benchmark --n-bonds 1000 --seed 42

run:
	PYTHONPATH=src $(PYTHON) -m yubi_valuation.cli run

clean:
	rm -rf build dist *.egg-info .pytest_cache src/*.egg-info
