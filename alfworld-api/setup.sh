#!/usr/bin/env bash
set -euo pipefail

# Run from alfworld-api/ with the simulator virtual environment active.
uv pip install 'alfworld==0.3.3' -e .
uv pip uninstall opencv-python
export ALFWORLD_DATA="${ALFWORLD_DATA:-$HOME/.cache/alfworld}"
alfworld-download
