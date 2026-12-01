# Ascend Inference Lab (AIL) v0.4 — P0 Foundation

This repository implements the AIL v0.4 P0 foundation scoped by `P0_TEAMWORK.md` and `docs/architecture.md`.

## Scope (M0)

- Backend-neutral execution and buffer contracts (`ail/contracts/`), preserving the `T0` TLA extension boundary without implementing TLA or future engine layers.
- Reproducible environment configuration (`configs/`, `runners/`, `Makefile`) parameterized by environment variables rather than personal paths or physical device IDs.
- Pinned upstream stack recorded in `upstream.lock` (`hw-native-sys/pypto`, `simpler`, `pto-isa`, `pypto-lib`, `PTOAS`).

## Environment Variables

| Variable | Purpose |
|---|---|
| `AIL_PYTHON` | Python >= 3.12 interpreter in the isolated AIL virtualenv |
| `AIL_CANN_SETUP` | Path to CANN `set_env.sh` |
| `AIL_DEPS_DIR` | External directory holding cloned `hw-native-sys` dependencies |
| `AIL_EVIDENCE_DIR` | External directory for raw R0–R5 and probe logs/traces |
| `PTOAS_ROOT` | Directory containing `PTOAS v0.79` (`ptoas` / `ptoas.sh`) |
| `ASCEND_RT_VISIBLE_DEVICES` | Authorized physical NPU card ID (maps to logical `device_id=0`) |
| `AIL_DEVICE_ID` | Optional logical device ID override (default `0`) |

## Isolated Environment Setup

```bash
export PYTHONNOUSERSITE=1
uv venv --python /usr/bin/python3.12 --seed "$AIL_VENV_DIR"
source "$AIL_VENV_DIR/bin/activate"

# Install build constraints, CPU PyTorch BEFORE pypto (avoids CUDA wheels), and PTOAS v0.79 (cp312)
export PIP_CONSTRAINT="$AIL_DEPS_DIR/pypto/build-constraints.txt"
python -m pip install "torch==2.10.0" --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps "$AIL_DEPS_DIR/ptoas-0.79-cp312-cp312-manylinux_2_34_x86_64.whl"
export PTOAS_ROOT="$AIL_VENV_DIR"

# Source CANN and re-prepend venv purelib so CANN pypto (0.3.0) does not shadow hw-native-sys/pypto
source "$AIL_CANN_SETUP"
export PATH="$AIL_VENV_DIR/bin:$PATH"
export PYTHONPATH="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'):${PYTHONPATH:-}"

# Note: on CANN 9.3.0 (V100R001C13B066), simpler requires a 1-line compatibility patch
# documented in upstream.lock (`namespace ccu = hcomm::ccu;` in
# `$AIL_DEPS_DIR/pypto/runtime/src/a5/platform/onboard/host/ccu_domain_registration_hcomm.cpp:29`).
CMAKE_BUILD_PARALLEL_LEVEL=8 \
SKBUILD_CMAKE_DEFINE="PYPTO_DEBUG_INFO_LEVEL=1;PYPTO_EXTERNAL_BUILD_JOBS=2" \
python -m pip install --no-build-isolation --no-deps -e "$AIL_DEPS_DIR/pypto"

python -m pip install --no-build-isolation --no-deps \
  --config-settings="build.targets=build_package_a5" \
  -e "$AIL_DEPS_DIR/pypto/runtime"
```

## Entrypoints

```bash
# CPU contract & config tests (no NPU required)
make test-cpu AIL_PYTHON="$AIL_VENV_DIR/bin/python"

# Environment, anti-shadowing, Card health, and P0-DT check
make doctor \
  AIL_PYTHON="$AIL_VENV_DIR/bin/python" \
  AIL_CANN_SETUP="$AIL_CANN_SETUP" \
  AIL_DEPS_DIR="$AIL_DEPS_DIR" \
  AIL_EVIDENCE_DIR="$AIL_EVIDENCE_DIR" \
  PTOAS_ROOT="$PTOAS_ROOT" \
  ASCEND_RT_VISIBLE_DEVICES="$CARD_ID"

# M1 NPU foundation suite & M2 megakernel probes (skip cleanly until integrated)
make test-npu
make bench-mk
```

## `P0-DT` Status

If the host has zero `Ascend950DT` devices (`npu-smi info`), `runners/doctor.py` records `P0-DT` as `NOT_RUN` / `BLOCKED` in `${AIL_EVIDENCE_DIR}/r0/dt_check.log`. `Ascend950PR` results never substitute for `Ascend950DT`.
