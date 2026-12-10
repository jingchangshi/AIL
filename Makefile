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

define RUN_AGENT_GATES_HOST_GATE
	set -euo pipefail
	AG_ARGS=(run --adapter ail-npu --source "$(CURDIR)" --gate "$(1)")
	if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
	if [ -n "$(AIL_NPU_ENV_FILE)" ]; then AG_ARGS+=(--env-file "$(AIL_NPU_ENV_FILE)"); fi
	PYTHONPATH="$${PYTHONPATH:+$$PYTHONPATH:}$(AGENT_GATES_ROOT)" \
		"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"
endef

define RUN_AGENT_GATES_NPU_GATE
	set -euo pipefail
	AG_PYTHONPATH="$${PYTHONPATH:+$$PYTHONPATH:}$(AGENT_GATES_ROOT)"
	if [ -z "$(AIL_NPU_DEVICE_ID)" ] || [ -z "$(AIL_NPU_ENV_FILE)" ]; then
		AG_ARGS=(run-pool --workspace "$(AGENT_GATES_WORKSPACE)" --adapter ail-npu --source "$(CURDIR)" $(1) --verify-requirements --json)
		if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
		if [ -n "$(AIL_NPU_DEVICE_ID)" ]; then
			AG_ARGS+=(--device-pool "$(AIL_NPU_DEVICE_ID)")
		elif [ -n "$(AIL_NPU_DEVICE_POOL)" ]; then
			AG_ARGS+=(--device-pool "$(AIL_NPU_DEVICE_POOL)")
		fi
		PYTHONPATH="$$AG_PYTHONPATH" \
			"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"
	else
		AG_ARGS=(run --adapter ail-npu --source "$(CURDIR)" $(1) --device-id "$(AIL_NPU_DEVICE_ID)" --json)
		if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
		AG_ARGS+=(--env-file "$(AIL_NPU_ENV_FILE)")
		RUN_RC=0
		RUN_OUT="$$(PYTHONPATH="$$AG_PYTHONPATH" "$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}")" || RUN_RC=$$?
		printf '%s\n' "$$RUN_OUT"
		if [ "$$RUN_RC" -ne 0 ]; then
			exit "$$RUN_RC"
		fi
		RUN_ID="$$(printf '%s' "$$RUN_OUT" | "$(AGENT_GATES_PYTHON)" -c 'import json,sys; print(json.load(sys.stdin)["runId"])')"
		VERIFY_ARGS=(verify --run-id "$$RUN_ID" --json)
		if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then VERIFY_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
		PYTHONPATH="$$AG_PYTHONPATH" \
			"$(AGENT_GATES_PYTHON)" -m agent_gates "$${VERIFY_ARGS[@]}"
	fi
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
	if [ -d "tests/p1" ]; then TEST_DIRS="$$TEST_DIRS tests/p1"; fi
	if [ -d "tests/p2" ]; then TEST_DIRS="$$TEST_DIRS tests/p2"; fi
	if [ -d "tests/e2e/p2" ]; then TEST_DIRS="$$TEST_DIRS tests/e2e/p2"; fi
	if [ -d "tests/serving" ]; then TEST_DIRS="$$TEST_DIRS tests/serving"; fi
	if [ -d "tests/p5" ]; then TEST_DIRS="$$TEST_DIRS tests/p5"; fi
	if [ -d "tests/p6" ]; then TEST_DIRS="$$TEST_DIRS tests/p6"; fi
	PATH="$$PY_BIN:$$PATH" \
		PYTHONPATH="$(CURDIR)$${PYTHONPATH:+:$$PYTHONPATH}" \
		ASCEND_RT_VISIBLE_DEVICES="" \
		"$(AIL_PYTHON)" -m pytest $$TEST_DIRS -m "not npu"

gate-cpu:
	$(call RUN_AGENT_GATES_HOST_GATE,ail-npu-cpu)

gate-build:
	$(call RUN_AGENT_GATES_HOST_GATE,ail-npu-build)

gate-device test-npu:
	$(call RUN_AGENT_GATES_NPU_GATE,--gate ail-npu-device)

gate-e2e test-e2e:
	$(call RUN_AGENT_GATES_NPU_GATE,--gate ail-npu-e2e)

gate-megakernel bench-mk:
	$(call RUN_AGENT_GATES_NPU_GATE,--gate ail-npu-megakernel)

gate-gdn probe-gdn:
	$(call RUN_AGENT_GATES_NPU_GATE,--gate ail-npu-gdn)

gate-all:
	$(call RUN_AGENT_GATES_NPU_GATE,--all)

gate-pool:
	set -euo pipefail
	AG_ARGS=(run-pool --workspace "$(AGENT_GATES_WORKSPACE)" --adapter ail-npu --source "$(CURDIR)" --gate "$(AGENT_GATES_GATE)" --verify-requirements --json)
	if [ -n "$(AIL_EVIDENCE_ROOT)" ]; then AG_ARGS+=(--evidence-root "$(AIL_EVIDENCE_ROOT)"); fi
	if [ -n "$(AIL_NPU_DEVICE_POOL)" ]; then AG_ARGS+=(--device-pool "$(AIL_NPU_DEVICE_POOL)"); fi
	PYTHONPATH="$${PYTHONPATH:+$$PYTHONPATH:}$(AGENT_GATES_ROOT)" \
		"$(AGENT_GATES_PYTHON)" -m agent_gates "$${AG_ARGS[@]}"
