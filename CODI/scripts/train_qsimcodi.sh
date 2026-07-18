#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

export SAVE_DIR="${SAVE_DIR:-$REPO_ROOT/outputs/qsimcodi-k${K:-64}}"
export TRAIN_VARIANT=qsimcodi

# Q-SIM-CODI shares the Q-CODI recipe and enables the auxiliary decoder.
bash "$SCRIPT_DIR/train_qcodi.sh"
