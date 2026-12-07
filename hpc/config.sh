#!/bin/bash
# Shared settings for setup_env.sh, submit_v1.sh and submit_v2.sh.
# Edit these values once.

WS_NAME="anon"                         # workspace name (ws_allocate / ws_find)
WS_DAYS=60                             # workspace lifetime in days (extend with: ws_extend anon 60)
PY_MODULE="devel/python/3.12.3-gnu-14.2"   # cluster default; vLLM supports Python 3.12
MODEL_ID="google/gemma-4-31B-it"       # Hugging Face repo of Gemma 4 31B instruction-tuned (gated: accept license first)
INPUT_FILE="sample_1200_seed42_with_text.csv"

WS="$(ws_find "$WS_NAME" 2>/dev/null || true)"   # "|| true": a missing workspace must not abort scripts using set -e
# Project folder = the folder that contains hpc/ (wherever you cloned / copied it)
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="$WS/venv"
MODEL_DIR="$WS/models/$(basename "$MODEL_ID")"
