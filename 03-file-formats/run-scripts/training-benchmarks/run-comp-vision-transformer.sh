#!/bin/bash
#SBATCH --job-name=comp-vit
#SBATCH --output=./run-scripts/training-benchmarks/comp-vision-transformer-%j.out
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=standard-g   # whole node for clean timings, billed for 8 GCDs; small-g is cheaper for tests
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-gpu=60G
#SBATCH --time=01:00:00

# this module facilitates the use of singularity containers on LUMI
module purge
module load Local-LAIF lumi-aif-singularity-bindings

# choose container
SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif

export MPICH_MPIIO_STATS=1
export MPICH_MEMORY_REPORT=1

# set MIOPEN temp folder
export MIOPEN_CUSTOM_CACHE_DIR="/tmp/miopen-cache-${USER}"
export MIOPEN_USER_DB_PATH="/tmp/miopen-config-${USER}"
srun mkdir -p "$MIOPEN_CUSTOM_CACHE_DIR" "$MIOPEN_USER_DB_PATH"

# Set your TORCH_HOME cache to scratch to avoid saving to home directory
# https://docs.pytorch.org/docs/2.13/hub.html#where-are-my-downloaded-models-saved
export TORCH_HOME="/scratch/${SLURM_JOB_ACCOUNT}/${USER}/torch_home"
mkdir -p "$TORCH_HOME"


if [[ $1 == 'squashfs' ]]; then
    SQUASH=data-formats/squashfs/train.squashfs
    IMAGES=/
    SQUASHVAL=data-formats/squashfs/val.squashfs
    srun singularity run -B $SQUASH:/train_images:image-src=$IMAGES -B $SQUASHVAL:/val_images:image-src=$IMAGES $SIF bash -c 'python run-scripts/training-benchmarks/compare-dataset-training.py -n 7 -ff "squashfs"'
elif [[ $1 == 'lmdb' ]]; then
    export SINGULARITYENV_PREPEND_PATH=/user-software/bin # gives access to packages inside the container
    srun singularity run -B venv.sqsh:/user-software:image-src=/ $SIF bash -c 'python run-scripts/training-benchmarks/compare-dataset-training.py -n 7 -ff "lmdb"'
elif [[ $1 == 'hdf5' ]]; then
    srun singularity run $SIF bash -c 'python run-scripts/training-benchmarks/compare-dataset-training.py -n 7 -ff "hdf5"'
fi
