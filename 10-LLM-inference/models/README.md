# Launch scripts for other models

You can use these models the same way as Qwen3.8-27B in [Workflow A](../README.md#workflow-a-server-client-mode). Update the project ID in the script and submit it from the `10-LLM-inference/` directory:

```bash
sbatch models/<script>.sh
```

Then continue from [Step 2](../README.md#step-2-interact-with-the-server).

Most of the scripts also turn on tool calling (`--enable-auto-tool-choice` and `--tool-call-parser`), which lets the model call functions through the OpenAI-compatible API.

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
