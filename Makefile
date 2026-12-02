SHELL := /bin/bash
.ONESHELL:

export PYTHONNOUSERSITE := 1

AIL_PYTHON ?= python3
AIL_EVIDENCE_DIR ?=
AIL_STRICT_NPU ?= 0
AIL_CPU_ONLY ?= 0
AIL_DT_ONLY ?= 0
AIL_DOCTOR_JSON ?= 0

# External AgentGates runner configuration (no personal absolute paths in tracked source)
AGENT_GATES_ROOT ?= ../AgentGates
AGENT_GATES_PYTHON ?= $(AGENT_GATES_ROOT)/.venv/bin/python
AGENT_GATES_WORKSPACE ?= ail
AGENT_GATES_GATE ?= ail-npu-device
AIL_EVIDENCE_ROOT ?=
AIL_NPU_DEVICE_ID ?=
AIL_NPU_DEVICE_POOL ?=
AIL_NPU_ENV_FILE ?=

define RUN_AGENT_GATES_GATE
	set -euo pipefail
	AG_ARGS=(run --adapter ail-npu --source "$(CURDIR)" --gate "$(1)")
	if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
	if [ -n "$(AIL_NPU_DEVICE_ID)" ]; then AG_ARGS+=(--device-id "$(AIL_NPU_DEVICE_ID)"); fi
	if [ -n "$(AIL_NPU_ENV_FILE)" ]; then AG_ARGS+=(--env-file "$(AIL_NPU_ENV_FILE)"); fi
	PYTHONPATH="$(AGENT_GATES_ROOT)$${PYTHONPATH:+:$$PYTHONPATH}" \
		"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"
endef

.PHONY: doctor test-cpu test-npu test-e2e bench-mk probe-gdn \
	gate-cpu gate-build gate-device gate-e2e gate-megakernel gate-gdn gate-all gate-pool

doctor:
	set -euo pipefail
	DOC_FLAGS=()
	if [ "$(AIL_CPU_ONLY)" = "1" ]; then DOC_FLAGS+=(--cpu-only); fi
	if [ "$(AIL_STRICT_NPU)" = "1" ]; then DOC_FLAGS+=(--strict-npu); fi
	if [ "$(AIL_DT_ONLY)" = "1" ]; then DOC_FLAGS+=(--dt-only); fi
	if [ "$(AIL_DOCTOR_JSON)" = "1" ]; then DOC_FLAGS+=(--json); fi
	if [ -n "$(AIL_EVIDENCE_DIR)" ]; then DOC_FLAGS+=(--evidence-dir "$(AIL_EVIDENCE_DIR)"); fi
	PYTHONPATH="$(CURDIR)$${PYTHONPATH:+:$$PYTHONPATH}" \
		"$(AIL_PYTHON)" -m runners.doctor "$${DOC_FLAGS[@]}"

test-cpu:
	set -euo pipefail
	PY_BIN="$$(dirname "$$(command -v "$(AIL_PYTHON)")")"
	TEST_DIRS="tests/unit"
	if [ -d "tests/foundation" ]; then TEST_DIRS="$$TEST_DIRS tests/foundation"; fi
	PATH="$$PY_BIN:$$PATH" \
		PYTHONPATH="$(CURDIR)$${PYTHONPATH:+:$$PYTHONPATH}" \
		ASCEND_RT_VISIBLE_DEVICES="" \
		"$(AIL_PYTHON)" -m pytest $$TEST_DIRS -m "not npu and not e2e"

gate-cpu:
	$(call RUN_AGENT_GATES_GATE,ail-npu-cpu)

gate-build:
	$(call RUN_AGENT_GATES_GATE,ail-npu-build)

gate-device test-npu:
	$(call RUN_AGENT_GATES_GATE,ail-npu-device)

gate-e2e test-e2e:
	$(call RUN_AGENT_GATES_GATE,ail-npu-e2e)

gate-megakernel bench-mk:
	$(call RUN_AGENT_GATES_GATE,ail-npu-megakernel)

gate-gdn probe-gdn:
	$(call RUN_AGENT_GATES_GATE,ail-npu-gdn)

gate-all:
	set -euo pipefail
	AG_ARGS=(run --adapter ail-npu --source "$(CURDIR)" --all)
	if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
	if [ -n "$(AIL_NPU_DEVICE_ID)" ]; then AG_ARGS+=(--device-id "$(AIL_NPU_DEVICE_ID)"); fi
	if [ -n "$(AIL_NPU_ENV_FILE)" ]; then AG_ARGS+=(--env-file "$(AIL_NPU_ENV_FILE)"); fi
	PYTHONPATH="$(AGENT_GATES_ROOT)$${PYTHONPATH:+:$$PYTHONPATH}" \
		"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"

gate-pool:
	set -euo pipefail
	AG_ARGS=(run-pool --workspace "$(AGENT_GATES_WORKSPACE)" --adapter ail-npu --gate "$(AGENT_GATES_GATE)" --verify-requirements --json)
	if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
	if [ -n "$(AIL_NPU_DEVICE_POOL)" ]; then AG_ARGS+=(--device-pool "$(AIL_NPU_DEVICE_POOL)"); fi
	PYTHONPATH="$(AGENT_GATES_ROOT)$${PYTHONPATH:+:$$PYTHONPATH}" \
		"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"
