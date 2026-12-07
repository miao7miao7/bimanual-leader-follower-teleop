#!/usr/bin/env bash
set -euo pipefail
workspace_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$workspace_dir/src${PYTHONPATH:+:$PYTHONPATH}"

if [ -n "${CONDA_PREFIX:-}" ] && [ -x "$CONDA_PREFIX/bin/python" ]; then
  python_bin="$CONDA_PREFIX/bin/python"
elif [ -x "$HOME/miniconda3/envs/openarm/bin/python" ]; then
  python_bin="$HOME/miniconda3/envs/openarm/bin/python"
else
  python_bin="$(command -v python3)"
fi
exec "$python_bin" -m bimanual_teleop.cli gui "$@"
