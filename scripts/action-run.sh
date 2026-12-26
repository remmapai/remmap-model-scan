#!/usr/bin/env bash
set -euo pipefail
ACTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${ACTION_DIR}/src:${PYTHONPATH:-}"
TARGET="${INPUT_PATH:?path input is required}"
FAIL_ON="${INPUT_FAIL_ON:-high}"
if [[ "${FAIL_ON}" == "never" ]]; then
  FAIL_ON="none"
fi
SARIF_FILE="${INPUT_SARIF_FILE:-}"
MBOM_FILE="${INPUT_MBOM_FILE:-}"
BASELINE="${INPUT_BASELINE:-}"
CHANGED_SINCE="${INPUT_CHANGED_SINCE:-}"

ARGS=(scan "${TARGET}" --fail-on "${FAIL_ON}")
if [[ -n "${BASELINE}" ]]; then
  ARGS+=(--baseline "${BASELINE}")
fi
if [[ -n "${CHANGED_SINCE}" ]]; then
  ARGS+=(--changed-since "${CHANGED_SINCE}")
fi

if [[ -n "${MBOM_FILE}" ]]; then
  python3 -m remmap_model_scan mbom "${TARGET}" --format json --output "${MBOM_FILE}"
fi

if [[ -n "${SARIF_FILE}" ]]; then
  python3 -m remmap_model_scan "${ARGS[@]}" --format sarif --output "${SARIF_FILE}" --fail-on none
  python3 -m remmap_model_scan "${ARGS[@]}"
else
  python3 -m remmap_model_scan "${ARGS[@]}"
fi
