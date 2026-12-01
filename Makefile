SHELL := /bin/bash
.ONESHELL:

export PYTHONNOUSERSITE := 1

AIL_PYTHON ?= python3
AIL_CANN_SETUP ?=
AIL_EVIDENCE_DIR ?=
AIL_DEPS_DIR ?=
PTOAS_ROOT ?=
ASCEND_RT_VISIBLE_DEVICES ?=
AIL_STRICT_NPU ?= 0

define RUN_WITH_ENV
	set -euo pipefail
	if [ -n "$(AIL_CANN_SETUP)" ]; then
		set +u
		source "$(AIL_CANN_SETUP)"
		set -u
	fi
	VENV_BIN="$$(dirname "$(AIL_PYTHON)")"
	if [ "$$VENV_BIN" = "." ]; then VENV_BIN="$$(dirname "$$(command -v "$(AIL_PYTHON)")")"; fi
	VENV_SITE="$$($(AIL_PYTHON) -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
	export PATH="$$VENV_BIN:$$PATH"
	export PYTHONPATH="$(CURDIR):$$VENV_SITE$${PYTHONPATH:+:$$PYTHONPATH}"
	export PYTHONNOUSERSITE=1
	if [ -n "$(AIL_EVIDENCE_DIR)" ]; then export AIL_EVIDENCE_DIR="$(AIL_EVIDENCE_DIR)"; fi
	if [ -n "$(AIL_DEPS_DIR)" ]; then export AIL_DEPS_DIR="$(AIL_DEPS_DIR)"; fi
	if [ -n "$(PTOAS_ROOT)" ]; then export PTOAS_ROOT="$(PTOAS_ROOT)"; fi
	if [ -n "$(ASCEND_RT_VISIBLE_DEVICES)" ]; then export ASCEND_RT_VISIBLE_DEVICES="$(ASCEND_RT_VISIBLE_DEVICES)"; fi
endef

.PHONY: doctor test-cpu test-npu bench-mk

doctor:
	$(RUN_WITH_ENV)
	STRICT_FLAG=""
	if [ "$(AIL_STRICT_NPU)" = "1" ]; then STRICT_FLAG="--strict-npu"; fi
	$(AIL_PYTHON) -m runners.doctor $$STRICT_FLAG

test-cpu:
	$(RUN_WITH_ENV)
	TEST_DIRS="tests/unit"
	if [ -d "tests/foundation" ]; then TEST_DIRS="$$TEST_DIRS tests/foundation"; fi
	$(AIL_PYTHON) -m pytest $$TEST_DIRS -m "not npu and not e2e"

test-npu:
	@if [ ! -d "tests/foundation" ]; then \
		echo "[SKIP] M1 tests/foundation/ not present yet; skipping NPU foundation suite."; \
		exit 0; \
	fi
	$(RUN_WITH_ENV)
	if [ -z "$${AIL_CANN_SETUP:-}" ] || [ -z "$${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then \
		echo "[ERROR] AIL_CANN_SETUP and ASCEND_RT_VISIBLE_DEVICES must be set for test-npu." >&2; \
		exit 2; \
	fi
	$(AIL_PYTHON) -m pytest tests/foundation -m npu

bench-mk:
	@if [ ! -d "experiments/megakernel" ] && [ ! -f "tests/probes/test_mk0_mk1.py" ]; then \
		echo "[SKIP] M2 experiments/megakernel not present yet; skipping bench-mk."; \
		exit 0; \
	fi
	$(RUN_WITH_ENV)
	if [ -f "tests/probes/test_mk0_mk1.py" ]; then \
		$(AIL_PYTHON) -m pytest tests/probes/test_mk0_mk1.py -v; \
	else \
		$(AIL_PYTHON) -m experiments.megakernel.run_mk1; \
	fi
