PY = .venv/bin/python
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1
export UV_PYTHON_DOWNLOADS=never
export UV_CACHE_DIR ?= $(CURDIR)/.cache/uv
export MPLCONFIGDIR ?= $(CURDIR)/.cache/mpl
OUT ?= .local/evidence
.PHONY: bootstrap test demo browser vision acceptance verify release verify-real

bootstrap:
	test -x $(PY) || uv venv --python 3.12
	uv pip sync --require-hashes requirements-dev.txt
	uv pip install --no-build-isolation --no-deps -e .
test:
	.venv/bin/ruff check cadence research scripts tests
	$(PY) -m unittest discover -s tests
demo:
	$(PY) -m cadence.cli serve
browser:
	$(PY) -m scripts.browser $(BROWSER_ARGS)
vision:
	uv pip install --require-hashes -r requirements-vision.txt
	mkdir -p .local
	$(PY) -m cadence.cli models .local/models --fetch
acceptance:
	mkdir -p $(dir $(OUT))
	$(PY) -m cadence.acceptance $(OUT)
verify:
	$(PY) -m cadence.verify $(OUT)
	$(PY) -m cadence.controls $(OUT)
verify-real:
	$(PY) -m research.pop_verify
	$(PY) -m research.pop_audit
	$(PY) -m research.pop_wide_verify
	$(PY) -m research.continuous_verify
release:
	$(PY) -m scripts.release $(OUT) $(DEST)
