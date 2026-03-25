#!/usr/bin/env bash
CUDA_VISIBLE_DEVICES=1,2,3,4 \
uv run accelerate launch --num_processes 4 src/train_sdxl_lora.py