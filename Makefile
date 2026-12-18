PY := .venv/bin/python
export PYTHONPATH := src

.PHONY: help test download inspect lock clean

help:
	@echo "targets: test | download | inspect | lock | clean"

test:
	$(PY) -m pytest -q

download:
	$(PY) scripts/download_imperial.py

inspect:
	$(PY) scripts/inspect_imperial.py

lock:
	uv pip freeze --python $(PY) > requirements.lock

clean:
	rm -rf .pytest_cache src/*.egg-info
