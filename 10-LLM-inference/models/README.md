# Launch scripts for other models

You can use these models the same way as Qwen3.8-27B in [Workflow A](../README.md#workflow-a-server-client-mode). Update the project ID in the script and submit it from the `10-LLM-inference/` directory:

```bash
sbatch models/<script>.sh
```

Then continue from [Step 2](../README.md#step-2-interact-with-the-server).

Most of the scripts also turn on tool calling (`--enable-auto-tool-choice` and `--tool-call-parser`), which lets the model call functions through the OpenAI-compatible API.

## Limitations of LLMs inference on LUMI
- The version of vLLM that's bundled in the LAIFs containers usually lags behind the actual latest version, and it usually doesn't offer support for the most recent models. For example, as of Dec 31 2026, the vLLM version in the `multitorch-latest` container is 0.30.0, and the actual latest vLLM is 0.36.0
- Many of the latest LLMs natively come out in lower FP4-FP8 precision, and there's no hardware support for this on LUMI's MI250X's. Running such models on MI250X's will cause "upscaling" the precision on the fly to 16-bits which they do support, but it is more slow. You can also find "dequantised" versions of such LLMs, but the memory footprint would be ~2-4 times larger than the native lower precision version, and it would not offer any intelligence improvements that usually come with running LLMs in higher precision.
- Many of the latest LLMs (such as GLM-5.4, Kimi-K3.1-Pro, Deepseek-V4.1-Flash-1214, Mistral 5 Flash) have advanced architectures with sparse attention, and LUMI's MI250X lack kernels written for them. 

## Speed comparison

Output speed of some commonly used models, each on 2 GCDs:

| Model | One short request (tokens/s) | 64 short requests at a time (tokens/s in total) |
|---|---|---|
| gemma-4-26B-A4B-it | 88 | 1349 |
| qwen3.6-35B-A3B | 91 | 1177 |
| gpt-oss-120b | 50 | 949 |
| qwen3.8-27B | 31 | 856 |
| gemma-4-31b-it | 30 | 798 |

> **💡 NOTE:** Use these numbers only to roughly compare the speed of models with each other. The actual speed you get depends on the length of your prompts and responses, how many requests you send at a time, and whether the server has warmed up.

## Model-specific notes

- **Ministral 3 14B Reasoning:** remove the `extra_body={"chat_template_kwargs": ...}` line from [`chat_with_LLM.py`](../chat_with_LLM.py) and [`batched_inference_from_server.py`](../batched_inference_from_server.py) before using them with this model. Otherwise the requests fail with `chat_template is not supported for Mistral tokenizers`.
