#!/bin/bash
# One-time setup on a bwUniCluster 3.0 LOGIN node (light work only: installs and downloads).
#   bash hpc/setup_env.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"

# 1) Workspace (not backed up, deleted after expiry) -- private to you because it holds personal data
if [ -z "$WS" ]; then
    ws_allocate "$WS_NAME" "$WS_DAYS"
    WS="$(ws_find "$WS_NAME")"
    PROJECT_DIR="$WS/AAAI"; VENV_DIR="$WS/venv"; MODEL_DIR="$WS/models/$(basename "$MODEL_ID")"
fi
chmod 700 "$WS"
echo "Workspace: $WS"

# 2) Python environment
module load "$PY_MODULE"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install presidio-analyzer presidio-anonymizer "spacy>=3.7,<3.9" pandas pyarrow requests "vllm>=0.19.0" "transformers>=5.5.0" "huggingface_hub[cli]"
# vLLM >= 0.19.0 is the first release with Gemma 4 support (needs transformers >= 5.5.0)
python -c "import vllm, transformers; print('vllm', vllm.__version__, '| transformers', transformers.__version__)"
python -m spacy download en_core_web_lg

# 3) Model weights (compute nodes run offline). Gemma is gated on Hugging Face:
#    accept the license on the model page first, then log in once with: hf auth login
mkdir -p "$MODEL_DIR"
hf download "$MODEL_ID" --local-dir "$MODEL_DIR"

echo "Done. Copy the AAAI folder to $PROJECT_DIR, then: bash hpc/submit_v1.sh --test"
