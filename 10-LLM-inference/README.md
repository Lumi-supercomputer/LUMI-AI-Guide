# LLM inference
This chapter describes how to perform Large Language Model (LLM) inference on LUMI using vLLM. [vLLM](https://docs.vllm.ai/en/latest/) is a popular and memory-efficient inference engine for hosting LLMs.  

In this chapter, we will demonstrate how to run a vLLM server with [`Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), and how to use Python scripts for both interactive and batch inference. Launch scripts for other models, such as Gemma 4 and gpt-oss, are in [`models/`](models/README.md).

This chapter uses a pinned and date-stamped container `lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif` which includes vLLM that is optimised for running on LUMI. 

> **💡 Note for production:** For your own workloads, you can check `/appl/local/laifs/containers/` for a newer container. We recommend pinning to the latest specific date-stamped container rather than using the `latest` symlink to prevent unexpected updates from breaking your scripts.

## Why vLLM?
vLLM is our recommended inference engine primarily due to two innovations:
- **Paged attention:** Efficiently manages KV (key-value) cache memory, allowing for much larger batch sizes, higher throughput and longer context windows.
- **Continuous batching:** Reduces latency by processing new requests as soon as old ones finish, rather than waiting for an entire batch to complete.

## Inference workflows
There are two ways to interact with a model:
| Workflow                  | Description                                                          | VRAM (GPU memory) & Loading Behaviour                                                                                                          | Best for...                                                                 |
|---------------------------|----------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------|
| **Server-client mode**    | Deploys vLLM as an OpenAI-compatible API server using a Unix socket. | Load once, run many: Weights are loaded into VRAM when the server starts and stay there until the Slurm job ends.                | Interactive testing, checking the model's 'vibe', troubleshooting, or building a chat interface. |
| **Offline (Python) mode** | Uses the LLM class directly within a Python script to process data.  | Load, process, exit: Weights are loaded into VRAM, all prompts are processed in a single high-speed burst, then VRAM is cleared. | High-throughput batch jobs, benchmarking, and processing static files.      |

> **💡 Note:** vLLM sometimes fails to start with `'ShmRingBuffer' object has no attribute 'shared_memory'`. This is a [known issue](https://github.com/vllm-project/vllm/issues/24580); just resubmit the job.

## The example scripts
In this chapter, we use three distinct Python scripts to demonstrate different ways of interacting with the model:
- [`chat_with_LLM.py`](chat_with_LLM.py): Enables an interactive, back-and-forth dialogue with the model, including chat history.
- [`batched_inference_from_server.py`](batched_inference_from_server.py): Sends hundreds of prompts simultaneously to a running vLLM server for fast dataset processing or benchmarking.
- [`batched_inference_from_Python.py`](batched_inference_from_Python.py): Starts vLLM directly in Python to load the model for fast dataset processing or benchmarking.

## Hardware requirements
For fast inference, the model weights should fit entirely in VRAM. The memory required for model weights depends on the number of parameters and the precision at which they are stored.

As a rule of thumb, at half precision (BF16/FP16), you need 2GB of VRAM per 1B parameters, plus 20% overhead for the KV cache and ROCm overhead. For [`Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B):
- **Weights:** 27B parameters × 2 bytes = **54GB**.
- **KV cache & overhead:** Adding the 20% buffer brings the total to **≈65GB**. Keep in mind that longer context size requires significantly more VRAM for the KV cache.

Since a single LUMI GCD has 64GB, one is not enough, so we use 2 GCDs (128GB total), which also gives us plenty of free memory for KV cache needed for large contexts. For a detailed breakdown of different models and [quantisation](https://huggingface.co/docs/transformers/main/en/quantization/overview) levels, you can use [this VRAM calculator](https://apxml.com/tools/vram-calculator).

> **💡 Note:** Beyond the weights, KV cache and ROCm overhead, some VRAM is also reserved for the HIP context and the RCCL communicator buffers used for tensor parallelism across GCDs. This memory is not counted by PyTorch's allocator, so leave some headroom in your budget.

### When the model does not fit
By default, vLLM reserves memory for the model's full advertised context length, which for modern models can be hundreds of thousands of tokens. If that does not fit, vLLM refuses to start and tells you that the KV cache needed for the maximum sequence length is larger than the available KV cache memory. Rather than immediately reaching for more GCDs, try three flags first: `--max-model-len` caps the context length and is by far the most effective knob, since KV cache memory scales linearly with it (if your prompts and answers stay below ~16k tokens, there is no reason to reserve room for 256k); `--gpu-memory-utilization` (default `0.9`) sets the fraction of each GCD vLLM may claim, and raising it to `0.95` frees a few extra GB, at the cost of less headroom for the untracked allocations mentioned above; and `--max-num-seqs` limits how many sequences are decoded concurrently, trading throughput for memory when you are processing a large batch. All three apply to Workflow A and the throughput test as command-line flags, and to Workflow B as the `max_model_len`, `gpu_memory_utilization` and `max_num_seqs` arguments of the `LLM` class in [`batched_inference_from_Python.py`](batched_inference_from_Python.py). If the model still does not fit after capping the context, increase `--gpus-per-node` and let `--tensor-parallel-size` follow, or pick a quantised checkpoint.

## Workflow A: Server-client mode
Use this if you want to keep the model loaded and interact with it multiple times.

### Step 1: Start the vLLM server
The [`start-vllm-server.sh`](start-vllm-server.sh) script asks Slurm for resources (2 GCDs for 2h, 14 CPU cores and 120GB of RAM), handles the environment setup and launches the model. **Update your project ID** and submit:

``` bash
sbatch start-vllm-server.sh
```

<details>
<summary><b>► Click here to see what the script is doing under the hood</b></summary>

#### What the launch script does
- **AI bindings:** We perform `module purge` and load `lumi-aif-singularity-bindings` to give LUMI containers access to the file system of the working directory.
- **MIOpen cache redirection:** We redirect the cache of MIOpen (AMD's library of deep-learning primitives) to a temporary directory to avoid collisions with other users on the same node. 
- **Storage redirection:** LLM weights can exceed hundreds of gigabytes, far surpassing the 20GB limit of the default `home` directory. To handle this, the script sets the `HF_HOME` environment variable to your project’s `/scratch/` directory.
- **vLLM cache redirection:** We redirect vLLM’s internal cache to your project’s `/scratch/` directory. This prevents the limited storage quota of your `$HOME` directory from being filled by temporary model artifacts.
- **Private communication:** Instead of hosting the server on a standard network port, the script creates a **Unix domain socket** (.sock file). There are two benefits of this approach:
    - **No port collisions:** It avoids the common "Address already in use" error that occurs if another user is using the same port on a shared node.
    - **Enhanced security:** The socket acts as a private gateway, removing the need for an API key. Access is restricted by file permissions and being on the same node (since only users with a job allocation on that node can access it), preventing other LUMI users from using your model instance.

For a deeper dive into the performance and security benefits of Unix domain sockets, see [this technical overview](https://dev.to/kanywst/the-magic-of-sock-why-modern-infrastructure-relies-on-unix-domain-sockets-4ohl). 

#### The execution command
The core of the script is the `srun` command, which launches the container and initialises the server:
``` bash
srun singularity run \
    $SIF \
    vllm serve $MODEL_NAME \
    --tensor-parallel-size $SLURM_GPUS_ON_NODE \
    --uds $SOCKET_FILE \
    --load-format runai_streamer \
    --attention-backend TRITON_ATTN
``` 
**Flags explained:**
- `vllm serve $MODEL_NAME` is the heart of the command that starts our vLLM server.
- `--tensor-parallel-size` tells vLLM how many GCDs to split the model across. We set this to `$SLURM_GPUS_ON_NODE` so it automatically matches our `#SBATCH` request.
- `--uds $SOCKET_FILE` creates the Unix domain socket we discussed earlier and connects the vLLM server to it.
- `--load-format runai_streamer` is a specialised loader that speeds up the transfer of model weights from the parallel file system to the GPUs, significantly reducing loading times for supported models.
- `--attention-backend TRITON_ATTN` is needed for hybrid models such as Qwen3.8, which mix standard attention with linear-attention layers. With them, vLLM's default ROCm attention can't use its fast kernel and falls back to a slow implementation.

</details>

### Step 2: Interact with the server
Interacting with a running vLLM server requires you to be on the same compute node as the server (and its socket file). We do this by 'jumping into' the compute node's shell, which is called **overlapping**.

1. **Monitor the startup:** 
    Find your job ID with `squeue --me`. As soon as your job status is `R` (Running), the model will start loading into VRAM, which takes time. Check the logs and wait for the "Application startup complete" message:

    ```bash
    tail -f slurm-<job-id>.out
    ```

2. **Enter the compute node's shell:** 
    When the server is ready, overlap into the allocated compute node:

    ```bash
    srun --overlap --jobid <job-id> --pty bash
    ```

3. **Set up the environment:**
    Save the long path to the container in the `SIF` variable and load the bindings to let the container 'see' the filesystem:
    ```bash
    export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-full-u24r72f21m50t213-20261203_155213.sif

    module purge
    module load Local-LAIF lumi-aif-singularity-bindings
    ```

4. **Launch a client script:**
    Now you can run either the interactive chat or the batched-API script:

    - **💬 Option 1: Interactive chat.** Best for having a back-and-forth conversation and quickly checking the model's "vibe" and output format.
        
        ```bash
        singularity run $SIF python chat_with_LLM.py
        ```
        > **💡 NOTE: Why the `httpx` transport in [`chat_with_LLM.py`](chat_with_LLM.py)?**
        > Standard LLM clients expect an `http://localhost:8000` address. Because we use a Unix socket for security and speed on LUMI, we use the `httpx.HTTPTransport(uds=socket_path)` to redirect the library's traffic into that `.sock` file.

    - **🚀 Option 2: Batched API inference.** Best for sending a lot of prompts, receiving the LLM's responses, and tweaking the prompts to run them again without reloading the model.
        ```bash
        singularity run $SIF python batched_inference_from_server.py
        ```    
        *The results will be saved to `results_from_server.json`.*

---

## Workflow B: Offline Python mode
Use this for high-throughput batch processing where you don't need interactive access to the model.

### Step 1: Submit the batch job
The [`run-offline-inference.sh`](run-offline-inference.sh) script asks Slurm for resources, handles the environment setup and executes the `batched_inference_from_Python.py` script inside the container. Update your project ID and submit:

```bash
sbatch run-offline-inference.sh
```

### Step 2: Check the results
Since this is a batch job, you won't see the output in your terminal. You can check the job's progress by reading the output file generated by Slurm:
```bash
tail -f slurm-<job-id>.out
```
Once the job finishes, the model's responses will be saved to `results_from_Python.json`. Each response starts with the model's reasoning, which ends with `</think>`.

---

## Run an offline throughput test
To understand how many tokens per second your setup can handle, you can run an offline benchmark. This sends a burst of requests to vLLM and measures the raw hardware input and output throughput without the overhead of an API server or data serialisation/deserialisation. Unlike Workflow B, which processes your own prompts and saves the responses, this test uses the standard ShareGPT dataset and discards the responses, so the results can be compared with other vLLM benchmarks. It is a standalone job independent of the workflows above. Update your project ID and submit:
```bash
sbatch test-throughput.sh
```

Once you submit the job, you can view the progress and the final throughput metrics (requests/s, total tokens/s, and output tokens/s) in the Slurm output file:
```bash
tail -f slurm-<job-id>.out
```

This script is mostly identical to `start-vllm-server.sh`. The main difference is that it downloads the ShareGPT dataset (about 650MB) to the node-local `/tmp` and runs the benchmark:

```bash
DATASET=/tmp/sharegpt-${SLURM_JOB_ID}.json
curl -sSfL -o "$DATASET" https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json

srun singularity run \
    $SIF \
    vllm bench throughput \
    --model $MODEL_NAME \
    --tensor-parallel-size $SLURM_GPUS_ON_NODE \
    --dataset-name sharegpt \
    --dataset-path $DATASET \
    --num-prompts 1000 \
    --load-format runai_streamer \
    --attention-backend TRITON_ATTN
```

**Flags explained:**
- `vllm bench throughput` runs vLLM in benchmarking mode.
- `--dataset-name sharegpt` and `--dataset-path $DATASET` select the downloaded ShareGPT dataset of prompts from real-world human/LLM conversations.
- `--num-prompts 1000` truncates the long dataset to 1000 entries.

---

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