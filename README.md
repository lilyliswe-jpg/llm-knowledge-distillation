# Language Model Knowledge Distillation Lab

An end-to-end knowledge distillation project
implemented locally on an Apple M5 Mac with
16 GB unified memory.

## Project Overview

This project explores response-based knowledge
distillation from Qwen3 4B to Gemma 3 1B
using supervised fine-tuning and QLoRA.

## Technical Stack

- Python
- Apple MLX / MLX-LM
- Qwen3 4B
- Gemma 3 1B
- SFT and QLoRA
- FastAPI
- React and Vite

## Training Configuration

- Teacher: Qwen3 4B
- Student: Gemma 3 1B
- Quantization: 4-bit
- Distillation samples: 79
- Training iterations: 20
- Learning rate: 1e-4
- Trainable parameters: 1.004 million
- Trainable parameter ratio: 0.077%
- Peak training memory: 1.644 GB

## Experimental Results

| Model | Test Accuracy |
|---|---|
| Original Gemma | 90% |
| Distilled Gemma | 100% |

The evaluation uses 10 held-out linear
equation problems. The sample size is too
small to establish general reasoning gains.

The SFT baseline requires manual review
because of answer-format parsing limitations.

## Features

- Automated training data generation
- Teacher-generated response filtering
- Supervised fine-tuning
- Knowledge distillation
- Automated model evaluation
- REST API for local inference
- Interactive three-model comparison dashboard

## Cost

All training and inference were performed
locally with zero additional cloud or API fees.

