#!/bin/bash
# Submit the FIRST version (ids, time, text) as a CPU job on bwUniCluster 3.0.
#
#   bash hpc/submit_v1.sh                      # full run, input from config.sh
#   bash hpc/submit_v1.sh --test               # 30-min test on the dev_cpu partition
#   bash hpc/submit_v1.sh --input other.csv    # different input file
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/config.sh"

PARTITION="cpu"; TIME="24:00:00"
while [ $# -gt 0 ]; do
    case "$1" in
        --test)  PARTITION="dev_cpu"; TIME="00:30:00" ;;
        --input) INPUT_FILE="$2"; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
    shift
done

[ -n "$WS" ] || { echo "Workspace '$WS_NAME' not found. Run hpc/setup_env.sh first."; exit 1; }
cd "$PROJECT_DIR"
mkdir -p logs
[ -f "$INPUT_FILE" ] || { echo "Input not found: $PROJECT_DIR/$INPUT_FILE"; exit 1; }

sbatch <<JOB
#!/bin/bash
#SBATCH --job-name=anon_v1
#SBATCH --partition=$PARTITION
#SBATCH --time=$TIME
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120000mb
#SBATCH --chdir=$PROJECT_DIR
#SBATCH --output=$PROJECT_DIR/logs/anon_v1_%j.log
set -euo pipefail
module load $PY_MODULE
source $VENV_DIR/bin/activate
python anonymize_hpc.py --input "$INPUT_FILE" --version v1 --n-process \$SLURM_CPUS_PER_TASK
JOB
