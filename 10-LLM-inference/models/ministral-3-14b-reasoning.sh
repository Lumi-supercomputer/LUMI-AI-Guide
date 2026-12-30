#!/bin/bash
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --gpus-per-node=1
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
# This is an older container (vLLM 0.20.1), because the model doesn't work with the newer ones.
export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r70f21m50t210-20260513_121430/lumi-multitorch-full-u24r70f21m50t210-20260513_121430.sif

# Where to store the huge models. Point this to your project's scratch directory.
export HF_HOME=/scratch/$SLURM_JOB_ACCOUNT/hf-cache/

# Redirect all vLLM cache files from $HOME to scratch.
export VLLM_CACHE_ROOT=/scratch/$SLURM_JOB_ACCOUNT/vllm-cache

# Model selection
MODEL_NAME="mistralai/Ministral-3-14B-Reasoning-2512"

# Socket file path
SOCKET_FILE=$TMPDIR/vllm-$SLURM_JOB_ID.sock

# Start vLLM
# Model-specific flags:
#   --attention-backend TRITON_ATTN
#       the default ROCm attention kernel doesn't work with this model, and the Triton one is faster.
#   --max-model-len 176000
#       caps the context length so the KV cache fits on a single GCD.
#   --tokenizer-mode mistral --config-format mistral
#       loads the model in Mistral's native format.
#   --reasoning-parser mistral
#       returns the model's thinking separately from the final answer (the `reasoning` field of the
#       response).
#   --enable-auto-tool-choice --tool-call-parser mistral
#       lets the model call tools (function calling) through the OpenAI-compatible API.
srun singularity run \
    $SIF \
    vllm serve $MODEL_NAME \
    --tensor-parallel-size $SLURM_GPUS_ON_NODE \
    --load-format runai_streamer \
    --attention-backend TRITON_ATTN \
    --max-model-len 176000 \
    --tokenizer-mode mistral --config-format mistral \
    --reasoning-parser mistral \
    --enable-auto-tool-choice --tool-call-parser mistral \
    --uds $SOCKET_FILE
