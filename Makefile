PY = .venv/bin/python
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export UV_PYTHON_DOWNLOADS=never

.PHONY: bootstrap test demo
bootstrap:
	uv venv --python 3.12
	uv pip sync --require-hashes requirements-dev.txt
	uv pip install --no-build-isolation --no-deps -e .
test:
	$(PY) -m unittest discover -s tests
demo:
	$(PY) -m cadence.cli demo probe.mkv
	$(PY) -m cadence.cli inspect probe.mkv --vtt probe.vtt
