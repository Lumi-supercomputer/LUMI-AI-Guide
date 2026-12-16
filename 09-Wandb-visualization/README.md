# 09. Wandb visualization

> [!NOTE]  
> If you wish to run the included examples on LUMI, have a look at the [quickstart](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/01-quickstart#readme) chapter for instructions on how to set up the required environment.

[Weights & Biases](https://docs.wandb.ai/) is an AI developer platform consisting of three major components: [Models](https://docs.wandb.ai/guides/models/), [Weave](https://wandb.github.io/weave/) and [Core](https://docs.wandb.ai/guides/core/). These components provide features such as tracking your runs, models and datasets, visualizing data and hyperparameter sweeps.


## Initializing Wandb

The [W&B QuickStart](https://docs.wandb.ai/quickstart/) consists of 2 simple steps: registering an account and authenticating with the API key on LUMI.

Registering and getting the API key can be done [here](https://wandb.ai/authorize). wandb is already installed in the container, so no `pip install` is needed. Log in once with the container's `wandb` command and paste the API key when prompted:

```bash
module purge
module load Local-LAIF lumi-aif-singularity-bindings
export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif
singularity exec $SIF wandb login
```

Your login details will be saved in `~/.netrc`, which can be deleted to effectively log out. Alternatively, run `export WANDB_API_KEY=<your_api_key>` before `sbatch`; the job and the container inherit it, and nothing is written to `~/.netrc`.

## Collecting Logs & Tracking Parameters

[Weights & Biases Models Experiments](https://docs.wandb.ai/guides/track/) provide a simple way to track machine learning experiments with a few lines of code. You can then review the results in an interactive dashboard.

Initialize a W&B Run object in your Python script or notebook with `wandb.init()` and pass a dictionary to the config parameter with key-value pairs of hyperparameter names and values. Since distributed runs use multiple processes, we set one of the processes to be responsible for collecting the logs. This can be done by using the `rank` environment variable assigned to every process created by Slurm. We can use this variable to assign the task of logging to the first process (rank 0):
```python
import wandb
...
rank = int(os.environ["RANK"])
if rank == 0:
    wandb.init(
        # set the wandb project where this run will be logged
        project="LUMI-visiontransformer",
        name="Example run",

        # track hyperparameters and run metadata
        config={
            "learning_rate": 0.001,
            "architecture": "vit_b_16",
            "epochs": 10,
            }
    )

```

To log our training accuracy and loss, we can add the logging function to the end of our training loop.

```python
    for epoch in range(epochs):
    ...
        if rank == 0:
            print(f"Accuracy: {100 * correct / total}%")
            wandb.log({"acc": 100 * correct / total, "loss": running_loss/len(train_loader)})
```

In addition to this, wandb automatically logs system metrics every 15 seconds. GPU metrics such as utilization, allocated memory, temperature and power are read from AMD's ROCm SMI library. Power is reported per MI250X module, so it only appears for every second GCD (`gpu.0`, `gpu.2`, ...). wandb also tracks network traffic, CPU, memory and disk utilization.

If everything is correct, wandb prints some information about the run when it starts, for example:
```bash
wandb: Tracking run with wandb version 0.31.3
wandb: Run data is saved locally in /pfs/lustrep4/scratch/project_xxxxxxxxx/dir/wandb/run-<date>_<time>-<run-id>
```
When the run is synced, the output also contains links to the project and to the run in the web interface.


## Wandb Web Interface

Open the project link from the job output to inspect the logs. `LUMI-visiontransformer` (the project name we provided in the initialization) should also be visible under `Your recent projects`. After selecting the project, you should be able to see the run that was just executed, which we named `Example run`. 

Under `Overview` you will be able to find general statistics of the run, such as the parameters we specified in the configuration, GPU count, Python version, run duration and so on.

![Wandb Overview](../assets/images/wandb_overview.png)

Under `Workspace`, the logs we collected (loss and accuracy in addition to system metrics) will be displayed.

![Wandb Workspace](../assets/images/wandb_workspace.png)

Finally, the `Logs` tab will show the output of the run after the initialization of Wandb. 

![Wandb Logs](../assets/images/wandb_logs.png)

### Table of contents

- [Home](..#readme)
- [01. QuickStart](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/01-quickstart#readme)
- [02. Setting up your own environment](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/02-setting-up-environment#readme)
- [03. File formats for training data](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/03-file-formats#readme)
- [04. Data Storage Options](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/04-data-storage#readme)
- [05. Multi-GPU and Multi-Node Training](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/05-multi-gpu-and-node#readme)
- [06. Monitoring and Profiling jobs](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/06-monitoring-and-profiling#readme)
- [07. TensorBoard visualization](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/07-TensorBoard-visualization#readme)
- [08. MLflow visualization](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/08-MLflow-visualization#readme)
- [09. Wandb visualization](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/09-Wandb-visualization#readme)
- [10. LLM Inference](https://github.com/Lumi-supercomputer/LUMI-AI-Guide/tree/main/10-LLM-inference#readme)
