#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${JTORCH_PYTHON:-$project/.venv/bin/python}"
export JITTOR_HOME="${JITTOR_HOME:-$project/.jittor-cache}"
export NVIDIA_TF32_OVERRIDE=0
export use_tensorcore=0
export DISABLE_MULTIPROCESSING=1
export PYTHONUNBUFFERED=1
export cc_path="${cc_path:-$(command -v g++)}"
export nvcc_path="${nvcc_path:-${CUDA_HOME:?Set CUDA_HOME to your CUDA toolkit}/bin/nvcc}"
export python_config_path="${python_config_path:-$("$python_bin" -c 'import sys; print(f"{sys.base_prefix}/bin/python{sys.version_info.major}.{sys.version_info.minor}-config")')}"
[[ -x "$nvcc_path" && -x "$python_config_path" ]] || { echo 'CUDA compiler or Python development config is missing' >&2; exit 1; }
exec "$python_bin" "$project/infer.py" "$@"
