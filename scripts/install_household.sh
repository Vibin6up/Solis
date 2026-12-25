#!/usr/bin/env bash
# Offline-friendly household installer for Solis Core (6-8 GB VRAM profile).
# Never modifies live system services, cloud accounts, or GPU power settings.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-${REPO_ROOT}/.venv}"

echo "[solis] Repo root: ${REPO_ROOT}"

if [ ! -d "${VENV_DIR}" ]; then
  echo "[solis] Creating venv at ${VENV_DIR} (--system-site-packages)..."
  "${PYTHON_BIN}" -m venv --system-site-packages "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
if ! "${VENV_PY}" -c "import localrsi" >/dev/null 2>&1; then
  echo "[solis] Installing localrsi[dev] (offline-safe --no-build-isolation fallback)..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "${VENV_PY}" --no-build-isolation -e ".[dev]" || \
      "${VENV_PY}" -m pip install --no-build-isolation --no-deps -e .
  else
    "${VENV_PY}" -m pip install --no-build-isolation -e ".[dev]" || \
      "${VENV_PY}" -m pip install --no-build-isolation --no-deps -e .
  fi
fi

if command -v bwrap >/dev/null 2>&1; then
  echo "[solis] Sandbox backend: $(command -v bwrap)"
else
  echo "[solis] WARN: bwrap not found; SandboxRunner will fall back to subprocess_rlimit."
fi

if [ -x "${HOME}/.elan/bin/lean" ]; then
  export PATH="${HOME}/.elan/bin:${PATH}"
  echo "[solis] Lean toolchain: $(lean --version | head -n1)"
elif command -v lean >/dev/null 2>&1; then
  echo "[solis] Lean toolchain: $(lean --version | head -n1)"
else
  echo "[solis] WARN: Lean 4 toolchain not found; formal LeanGate checks will be unavailable."
fi

echo "[solis] Running offline household replication verifier..."
"${VENV_PY}" scripts/verify_household_profile.py "$@"
