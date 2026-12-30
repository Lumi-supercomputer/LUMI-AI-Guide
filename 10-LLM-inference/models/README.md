# Launch scripts for other models

## Speed comparison

Output speed of some commonly used models, each on 2 GCDs:

| Model | One short request (tokens/s) | 64 short requests at a time (tokens/s in total) |
|---|---|---|
| Gemma 4 26B-A4B | 88 | 1349 |
| Qwen3.6-35B-A3B | 91 | 1177 |
| gpt-oss-120b | 50 | 949 |
| Qwen3.8-27B | 31 | 856 |
| Gemma 4 31B | 30 | 798 |

> **💡 NOTE:** Use these numbers only to compare the models with each other. The actual speed you get depends on the length of your prompts and responses, how many requests you send at a time, and whether the server has warmed up.

## Model-specific notes

- **Ministral 3 14B Reasoning:** remove the `extra_body={"chat_template_kwargs": ...}` line from [`chat_with_LLM.py`](../chat_with_LLM.py) before chatting with this model. Otherwise the request fails with `chat_template is not supported for Mistral tokenizers`.
