# Script to link uv and huggingface cache to goinfre

# uv
uv cache clean
export UV_CACHE_DIR="/goinfre/$USER/uv-cache"
export UV_PYTHON_INSTALL_DIR="/goinfre/$USER/uv-python"
export UV_LINK_MODE=copy
export UV_PROJECT_ENVIRONMENT="/goinfre/$USER/venvs/call-me-maybe"
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"
uv cache dir

# huggingface
rm -rf ~/.cache/huggingface
export HF_HOME="/goinfre/$USER/huggingface"
mkdir -p "$HF_HOME"
