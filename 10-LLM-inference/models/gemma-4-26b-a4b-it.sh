#!/bin/bash
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=14
#SBATCH --gpus-per-node=2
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
MODEL_NAME="google/gemma-4-26B-A4B-it"

# Socket file path
SOCKET_FILE=$TMPDIR/vllm-$SLURM_JOB_ID.sock

# vLLM's tool-calling chat template for this model, from the vLLM version in the container
CHAT_TEMPLATE=tool_chat_template_gemma4.jinja
curl -sSfL -o $CHAT_TEMPLATE https://raw.githubusercontent.com/vllm-project/vllm/v0.30.0/examples/$CHAT_TEMPLATE

# Start vLLM
# Model-specific flags:
#   --reasoning-parser gemma4
#       returns the model's thinking separately from the final answer (the `reasoning` field of the
#       response).
#   --enable-auto-tool-choice --tool-call-parser gemma4
#       lets the model call tools (function calling) through the OpenAI-compatible API.
#   --chat-template $CHAT_TEMPLATE
#       uses the tool-calling chat template downloaded above.
#   --default-chat-template-kwargs '{"enable_thinking": true}'
#       turns thinking on by default (Gemma 4 answers without thinking otherwise).
#   --limit-mm-per-prompt '{"video": 0}'
#       turns off video input, which makes vLLM crash at startup in this container.
srun singularity run \
    $SIF \
    vllm serve $MODEL_NAME \
    --tensor-parallel-size $SLURM_GPUS_ON_NODE \
    --load-format runai_streamer \
    --limit-mm-per-prompt '{"video": 0}' \
    --reasoning-parser gemma4 \
    --enable-auto-tool-choice --tool-call-parser gemma4 \
    --chat-template $CHAT_TEMPLATE \
    --default-chat-template-kwargs '{"enable_thinking": true}' \
    --uds $SOCKET_FILE
