# Shared by CRAFT launchers after PROJECT_ROOT has been set.
# Honor explicit overrides, an active virtualenv/Conda, then a repo-local venv.
if [[ -z "${CRAFT_PYTHON_BIN:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        CRAFT_PYTHON_BIN="$VIRTUAL_ENV/bin"
    elif [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
        CRAFT_PYTHON_BIN="$CONDA_PREFIX/bin"
    elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
        CRAFT_PYTHON_BIN="$PROJECT_ROOT/.venv/bin"
    fi
fi
if [[ -n "${CRAFT_PYTHON_BIN:-}" ]]; then
    export PATH="$CRAFT_PYTHON_BIN:$PATH"
    PYTHON="${PYTHON:-$CRAFT_PYTHON_BIN/python}"
fi
PYTHON="${PYTHON:-$(command -v python || command -v python3 || true)}"
if [[ -z "$PYTHON" ]] || ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo "Activate the CRAFT environment or set PYTHON to a Python executable." >&2
    exit 1
fi
PYTHON="$(command -v "$PYTHON")"
CRAFT_PYTHON_BIN="${CRAFT_PYTHON_BIN:-$(dirname "$PYTHON")}"
