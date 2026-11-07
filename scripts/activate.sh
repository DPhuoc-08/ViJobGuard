# Source from Bash: source scripts/activate.sh
_vijobguard_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$_vijobguard_root/.venv/bin/activate"
export JAVA_HOME="$_vijobguard_root/.runtime/java"
export PATH="$JAVA_HOME/bin:$_vijobguard_root/.tools/bin:$PATH"
export UV_CACHE_DIR="$_vijobguard_root/.runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$_vijobguard_root/.runtime/python"
export HF_HOME="$_vijobguard_root/.runtime/huggingface"
export MPLCONFIGDIR="$_vijobguard_root/.runtime/matplotlib"
export IPYTHONDIR="$_vijobguard_root/.runtime/ipython"
export JUPYTER_CONFIG_DIR="$_vijobguard_root/.runtime/jupyter/config"
export JUPYTER_DATA_DIR="$_vijobguard_root/.runtime/jupyter/data"
export JUPYTER_RUNTIME_DIR="$_vijobguard_root/.runtime/jupyter/runtime"
unset _vijobguard_root
