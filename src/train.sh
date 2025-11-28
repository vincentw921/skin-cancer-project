#!/usr/bin/env bash
CUDA_VISIBLE_DEVICES=1,2,3,4 accelerate launch train_sdxl_lora.py