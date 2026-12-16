#!/bin/bash
#SBATCH --job-name=comp-tiny-par
#SBATCH --output=./run-scripts/simple-benchmarks/comp-tiny-par-%j.out
#SBATCH --account=project_xxxxxxxxx
#SBATCH --partition=standard-g   # whole node for clean timings, billed for 8 GCDs; small-g is cheaper for tests
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH --mem-per-gpu=60G
#SBATCH --time=00:10:00

# this module facilitates the use of singularity containers on LUMI
module purge
module load Local-LAIF lumi-aif-singularity-bindings

# choose container
SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif


if [[ $1 == 'squashfs' ]]; then
    SQUASH=data-formats/squashfs/train.squashfs
    IMAGES=/
    srun singularity run -B $SQUASH:/train_images:image-src=$IMAGES $SIF bash -c 'python run-scripts/simple-benchmarks/compare-dataset-tiny.py -n 7 -ff "squashfs" -N 100000'
elif [[ $1 == 'lmdb' ]]; then
    export SINGULARITYENV_PREPEND_PATH=/user-software/bin # gives access to packages inside the container
    srun singularity run -B venv.sqsh:/user-software:image-src=/ $SIF bash -c 'python run-scripts/simple-benchmarks/compare-dataset-tiny.py -n 7 -ff "lmdb" -N 100000'
elif [[ $1 == 'hdf5' ]]; then
    srun singularity run $SIF bash -c 'python run-scripts/simple-benchmarks/compare-dataset-tiny.py -n 7 -ff "hdf5" -N 100000'
fi
