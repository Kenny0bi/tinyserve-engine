#!/bin/sh
# GPT-2 (target) and distilgpt2 (draft) weights plus the published tokenizer.
cd "$(dirname "$0")"
curl -L -o gpt2.safetensors "https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors"
curl -L -o distilgpt2.safetensors "https://huggingface.co/distilbert/distilgpt2/resolve/main/model.safetensors"
curl -L -o vocab.json "https://huggingface.co/openai-community/gpt2/resolve/main/vocab.json"
curl -L -o merges.txt "https://huggingface.co/openai-community/gpt2/resolve/main/merges.txt"
curl -L -o eval_text.txt "https://www.gutenberg.org/files/1342/1342-0.txt"
ls -la
