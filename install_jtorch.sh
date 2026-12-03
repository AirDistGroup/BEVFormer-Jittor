#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
base_python="${JTORCH_BASE_PYTHON:-python3.11}"
[[ "$(uname -s)" == Linux && "$(uname -m)" == x86_64 ]] || { echo 'Use x86-64 Linux or WSL2.' >&2; exit 1; }
for command in g++ git nvidia-smi; do
    command -v "$command" >/dev/null || { echo "Install $command first." >&2; exit 1; }
done
export nvcc_path="${nvcc_path:-${CUDA_HOME:?Set CUDA_HOME to a CUDA toolkit containing nvcc}/bin/nvcc}"
[[ -x "$nvcc_path" ]] || { echo "CUDA compiler not found: $nvcc_path" >&2; exit 1; }
"$base_python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 is required"'
export python_config_path="${python_config_path:-$("$base_python" -c 'import sys; print(sys.base_prefix + "/bin/python3.11-config")')}"
[[ -x "$python_config_path" ]] || { echo 'Install Python 3.11 development headers and python3.11-config.' >&2; exit 1; }
if [[ ! -x "$root/.venv/bin/python" ]]; then
    "$base_python" -m venv "$root/.venv"
fi
python_bin="$root/.venv/bin/python"
"$python_bin" -c 'import importlib.util; assert importlib.util.find_spec("torch") is None or importlib.util.find_spec("jtorch") is not None, "Use a JTorch environment without native PyTorch"'
"$python_bin" -m pip install --disable-pip-version-check -r "$root/requirements.txt"
export JITTOR_HOME="${JITTOR_HOME:-$root/.jittor-cache}"
export cc_path="${cc_path:-$(command -v g++)}"
export DISABLE_MULTIPROCESSING=1 NVIDIA_TF32_OVERRIDE=0 use_tensorcore=0
"$python_bin" "$root/scripts/check_runtime.py"
printf 'Setup complete. Follow README.md to run the three-scene example.\n'
