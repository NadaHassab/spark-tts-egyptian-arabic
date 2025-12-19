# Spark-TTS Fine-tuning for Egyptian Arabic

Fine-tune Spark-TTS to generate Egyptian Arabic speech using the Egyptian-ASR-MGB-3 dataset.

## Overview

This repository contains scripts to fine-tune the LLM component of Spark-TTS for Egyptian Arabic text-to-speech synthesis. Based on the [Spark-TTS-finetune](https://github.com/tuanh123789/Spark-TTS-finetune) framework.

## Features

- Convert Egyptian Arabic dataset to LJSpeech format
- Process data into training prompts
- Fine-tune Qwen-7B model with LoRA
- Support for Axolotl training framework

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Convert Dataset

Convert Egyptian-ASR-MGB-3 dataset to LJSpeech format:

```bash
python convert_dataset.py
```

This will create `LJSpeech-1.1/` directory with audio files and metadata.

### 2. Process Data

Create training prompts:

```bash
python -m src.process_data --data_dir LJSpeech-1.1 --output_dir processed_data
```

### 3. Train Model

Using Axolotl:

```bash
axolotl train config_axolotl/full_finetune.yml
```

Or using the custom training script:

```bash
python -m src.train
```

## Configuration

Training parameters can be adjusted in:
- `config_axolotl/full_finetune.yml` - Axolotl configuration
- `src/train.py` - Custom training script settings

### Key Parameters

- **Base Model**: Qwen-7B
- **LoRA**: rank=32, alpha=16
- **Batch Size**: 2 per device
- **Learning Rate**: 0.0001
- **Epochs**: 5
- **Sequence Length**: 4096 tokens

## Dataset

Uses the [Egyptian-ASR-MGB-3](https://huggingface.co/datasets/MightyStudent/Egyptian-ASR-MGB-3) dataset from HuggingFace.

## Output

After training, the fine-tuned model checkpoint will be saved in `spark-tts-out/`. Replace the original Spark-TTS LLM checkpoint with this trained model for Egyptian Arabic synthesis.

## Requirements

- Python 3.12+
- PyTorch 2.0+
- Transformers
- Axolotl
- CUDA-capable GPU

## License

Apache 2.0

## Acknowledgments

Based on [Spark-TTS](https://github.com/SparkAudio/Spark-TTS) and [Spark-TTS-finetune](https://github.com/tuanh123789/Spark-TTS-finetune).
