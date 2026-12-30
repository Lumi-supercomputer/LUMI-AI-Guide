#!/bin/bash
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=28
#SBATCH --gpus-per-node=4
#SBATCH --mem-per-gpu=60G
#SBATCH --time=02:00:00

# Load the bindings to give LUMI containers access to the file system of the working directory
module purge
module load Local-LAIF lumi-aif-singularity-bindings

# set MIOPEN temp folder
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}"
export MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
srun mkdir -p "$MIOPEN_CUSTOM_CACHE_DIR" "$MIOPEN_USER_DB_PATH"

# We use the PyTorch container provided by the LUMI AI Factory Services, which contains vLLM.
export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif

# Where to store the huge models. Point this to your project's scratch directory.
export HF_HOME=/scratch/$SLURM_JOB_ACCOUNT/hf-cache/

# Redirect all vLLM cache files from $HOME to scratch.
export VLLM_CACHE_ROOT=/scratch/$SLURM_JOB_ACCOUNT/vllm-cache

# Model selection
MODEL_NAME="Qwen/Qwen3-Coder-Next"

# Socket file path
SOCKET_FILE=$TMPDIR/vllm-$SLURM_JOB_ID.sock

# Start vLLM
# Model-specific flags:
#   --attention-backend TRITON_ATTN
#       the default ROCm attention kernel doesn't work with this model, and the Triton one is faster.
#   --enable-auto-tool-choice --tool-call-parser qwen3_xml
#       lets the model call tools (function calling) through the OpenAI-compatible API.
srun singularity run \
    $SIF \
    vllm serve $MODEL_NAME \
    --tensor-parallel-size $SLURM_GPUS_ON_NODE \
    --load-format runai_streamer \
    --attention-backend TRITON_ATTN \
    --enable-auto-tool-choice --tool-call-parser qwen3_xml \
    --uds $SOCKET_FILE
