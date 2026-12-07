#!/bin/bash
# Submit the SECOND version (llm_filter, paraphrase) as a GPU job on
# bwUniCluster 3.0. Input = the v1 output, so run submit_v1.sh first;
# the v2 output is the fully anonymized dataset.
# Gemma runs with vLLM on 2 x H100 (bf16 31B needs ~62 GB).
# If the job hits the time limit, submit it again: LLM results are cached in llm_cache/.
#
#   bash hpc/submit_v2.sh                      # full run, input = <INPUT_FILE>_anonymized_v1.csv
#   bash hpc/submit_v2.sh --test               # 30-min test on the dev_gpu_h100 partition
#   bash hpc/submit_v2.sh --a100-short         # gpu_a100_short: 4 x A100 40 GB, max 30 min
#   bash hpc/submit_v2.sh --partition gpu_h100_il --time 12:00:00 --gpus 2   # any partition / time / GPU count
#   bash hpc/submit_v2.sh --input other_anonymized_v1.csv    # different v1 output
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/config.sh"

PARTITION="gpu_h100"; TIME="48:00:00"; GPUS=2
INPUT_FILE="${INPUT_FILE%.*}_anonymized_v1.csv"   # default: the v1 output of the configured input
while [ $# -gt 0 ]; do
    case "$1" in
        --test)  PARTITION="dev_gpu_h100"; TIME="00:30:00" ;;
        --a100-short) PARTITION="gpu_a100_short"; TIME="00:30:00"; GPUS=4 ;;  # 4 x A100 40 GB, max 30 min
        --partition) PARTITION="$2"; shift ;;
        --time)  TIME="$2"; shift ;;
        --gpus)  GPUS="$2"; shift ;;
        --input) INPUT_FILE="$2"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

[ -n "$WS" ] || { echo "Workspace '$WS_NAME' not found. Run hpc/setup_env.sh first."; exit 1; }
cd "$PROJECT_DIR"
mkdir -p logs
[ -f "$INPUT_FILE" ] || { echo "Input not found: $PROJECT_DIR/$INPUT_FILE (run hpc/submit_v1.sh first)"; exit 1; }
[ -d "$MODEL_DIR" ] || { echo "Model not found: $MODEL_DIR. Run hpc/setup_env.sh first."; exit 1; }

sbatch <<JOB
#!/bin/bash
#SBATCH --job-name=anon_v2
#SBATCH --partition=$PARTITION
#SBATCH --time=$TIME
#SBATCH --gres=gpu:$GPUS
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --chdir=$PROJECT_DIR
#SBATCH --output=$PROJECT_DIR/logs/anon_v2_%j.log
set -euo pipefail
module load $PY_MODULE
source $VENV_DIR/bin/activate

# Run fully offline: nothing is downloaded or sent anywhere from the compute node
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# The FlashInfer sampler JIT-compiles CUDA code and needs nvcc, which compute nodes do not
# provide by default; use vLLM's built-in PyTorch sampler instead.
export VLLM_USE_FLASHINFER_SAMPLER=0

python anonymize_hpc.py --input "$INPUT_FILE" --version v2 \\
    --model-dir "$MODEL_DIR" --tensor-parallel $GPUS --n-process \${SLURM_CPUS_ON_NODE:-8}
JOB
