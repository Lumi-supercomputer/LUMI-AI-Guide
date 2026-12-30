#!/bin/bash
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --gpus-per-node=8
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
MODEL_NAME="nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"

# Socket file path
SOCKET_FILE=$TMPDIR/vllm-$SLURM_JOB_ID.sock

# This model can take longer to start than vLLM's default limit of 10 minutes.
export VLLM_ENGINE_READY_TIMEOUT_S=1200

# Only log errors: this model logs hundreds of thousands of harmless warnings while loading.
export VLLM_LOGGING_LEVEL=ERROR

# Start vLLM
# Model-specific flags:
#   --data-parallel-size 2
#       runs two engines on 4 GCDs each, with the model's experts split across all 8 GCDs.
#       The model doesn't fit on 4 GCDs.
#   --trust-remote-code
#       the model needs code from its Hugging Face repository.
#   --reasoning-parser deepseek_r1
#       returns the model's thinking separately from the final answer (the `reasoning` field of the
#       response).
#   --enable-auto-tool-choice --tool-call-parser qwen3_coder
#       lets the model call tools (function calling) through the OpenAI-compatible API.
srun singularity run \
    $SIF \
    vllm serve $MODEL_NAME \
    --tensor-parallel-size 4 \
    --load-format runai_streamer \
    --data-parallel-size 2 \
    --trust-remote-code \
    --reasoning-parser deepseek_r1 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    --uds $SOCKET_FILE
