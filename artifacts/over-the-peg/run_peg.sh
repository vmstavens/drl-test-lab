#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( "$1" != qualify && "$1" != train ) || ( $# -eq 2 && "$2" != --execute ) ]]; then
  printf 'Usage: bash run_peg.sh {qualify|train} [--execute]\n' >&2
  exit 2
fi
OTP_PHASE="$1"
OTP_RUN=false
if [[ $# -eq 2 ]]; then OTP_RUN=true; fi
OTP_BUNDLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(git rev-parse HEAD)" != 88b04fd34c7c997727b6da329fab24d549040557 ]]; then
  printf 'Checkout is not the pinned routing source.\n' >&2
  exit 1
fi
OTP_STUDY=runs/otp-target-qualification
OTP_EXTRA=()
if [[ "$OTP_PHASE" == train ]]; then
  OTP_STUDY=runs/otp-target-training
  OTP_EXTRA=("qualification=runs/otp-target-qualification/qualification.json")
fi
OTP_ARGS=(
  .venv/bin/python -u -m workflows.train_compiled_peg_rma
  --config-name=train_otp_nominal_compliant_100hz "phase=$([[ "$OTP_PHASE" == train ]] && printf phase1 || printf qualify)" seed=171244
  bootstrap.standalone_checkpoint=../otp-compliant-tcp/runs/otp-nominal-compliant-drlr/dp-train-20261218/models/final_model.pkl
  bootstrap.expected_checkpoint_sha256=cd8e5131ba9188635626eaa47f8c9c772238f5a29ad83e2c51c39e2e3298a652
  bootstrap.dataset_path=../otp-compliant-tcp/runs/otp-nominal-compliant-drlr/dp-working-collection-20261218/processed-train
  bootstrap.expected_dataset_sha256=b0962cbda45dfd8e89f8bb4a6aa6d9f37180acc2a54eac788b0c26176dc79578
  preparation=../otp-preparation-local "study_root=$OTP_STUDY" +runtime.isolate_host_validation=true
  "${OTP_EXTRA[@]}" "runtime.dry_run=$([[ "$OTP_RUN" == true ]] && printf false || printf true)"
)
if [[ "$OTP_RUN" == false ]]; then
  printf 'DRY RUN: '
  printf '%q ' "${OTP_ARGS[@]}"
  printf '\n'
  exit 0
fi
if [[ -e "$OTP_STUDY" || -e "${OTP_STUDY}-monitor" ]]; then
  printf 'Output already exists; preserve it and select a fresh output in this script.\n' >&2
  exit 1
fi
env JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.75 \
  MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  .venv/bin/python -u "$OTP_BUNDLE_DIR/monitor_hardware.py" \
  --output "${OTP_STUDY}-monitor" --interval 2 --gdb --execute -- "${OTP_ARGS[@]}"
