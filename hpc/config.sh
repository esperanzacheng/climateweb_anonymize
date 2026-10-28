#!/bin/bash
# Shared settings for setup_env.sh, submit_v1.sh and submit_v2.sh.
# Edit these values once.

WS_NAME="anon"                         # workspace name (ws_allocate / ws_find)
WS_DAYS=60                             # workspace lifetime in days (extend with: ws_extend anon 60)
PY_MODULE="devel/python"               # check the exact name with: module avail devel/python
MODEL_ID="google/gemma-4-31B-it"       # Hugging Face repo of Gemma 4 31B instruction-tuned (gated: accept license first)
INPUT_FILE="sample_1200_seed42_with_text.csv"

WS="$(ws_find "$WS_NAME" 2>/dev/null)"
PROJECT_DIR="$WS/AAAI"                 # copy of the AAAI folder (scripts, prompts, input data)
VENV_DIR="$WS/venv"
MODEL_DIR="$WS/models/$(basename "$MODEL_ID")"
