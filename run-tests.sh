#!/usr/bin/env bash
# Run pytest using the virtual environment

set -e

VENV=".venv"
REQS="requirements.txt"

# Create venv if missing
[ ! -d "$VENV" ] && python3 -m venv "$VENV" && "$VENV/bin/pip" install --upgrade pip

# Install dependencies if requirements.txt exists
[ -f "$REQS" ] && "$VENV/bin/pip" install -q -r "$REQS"

# Run pytest with coverage by default
# Use --cov to generate coverage report
# Pass all arguments through to allow customization
if [[ "$*" == *"--no-cov"* ]]; then
    # Remove --no-cov flag and run without coverage
    ARGS="${@/--no-cov/}"
    "$VENV/bin/pytest" $ARGS
else
    # Default: run with coverage
    "$VENV/bin/pytest" --cov=llama_cache_manager --cov-report=term-missing --cov-report=html "$@"
fi