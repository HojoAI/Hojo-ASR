# Hojo-ASR-V2

## Overview

### Introduction

[Hojo-ASR-V2](https://huggingface.co/HojoAI/Hojo-ASR-V2) is a high-performance conversational speech recognition model powered by the Qwen3 LLM decoder. It adopts the classic Encoder-Adapter-LLM framework, fully leveraging acoustic fine-grained features and strong LLM semantic capabilities.

Optimized with multi-stage modular training and reinforcement learning, the model specializes in complex real-world scenarios including noisy environments, informal pronunciation, oral correction and Chinese-English code-switching. It currently supports accurate recognition of Mandarin, English, Cantonese, and Sichuan dialect, delivering balanced accuracy and inference efficiency for industrial deployment.

### Improvements over Hojo-ASR-V1.5

- **Output text normalization** standardizes punctuation, capitalization, and other formatting details for more consistent transcripts.
- **Clean mode** is now available alongside standard transcription. Set `transcript_mode=1` in `model.run_infer()` to enable it.
- **Noisy and far-field recordings** are transcribed more accurately.
- **Overall recognition accuracy** has improved across evaluation datasets.

## Quickstart

### Environment Setup

The easiest way to use Hojo-ASR is to install the `hojo_asr_fa` Python package from PyPI.

```bash
conda create -n hojo-asr python=3.10
conda activate hojo-asr
```

Requires Python 3.10+, Linux, an NVIDIA Ampere/Ada/Hopper GPU, and FFmpeg shared libraries. Building Flash Attention also requires CUDA toolkit 12.0+ and a C++ compiler.

Install CUDA-enabled PyTorch and TorchAudio before Flash Attention and the inference library:

```bash
pip install "torch>=2.9.1,<2.10" "torchaudio>=2.9.1,<2.10" --index-url https://download.pytorch.org/whl/cu128
pip install "setuptools>=77.0.0" wheel packaging ninja
MAX_JOBS=1 NVCC_THREADS=1 pip install "flash-attn>=2.8.3,<2.9" --no-build-isolation
pip install hojo_asr_fa==0.2.0
```

### Sample Usage

```python
import argparse
from hojo_asr_fa import HOJO_ASR

parser = argparse.ArgumentParser()
parser.add_argument(
    "--batch_size", type=int, default=10, help="batch size for inference"
)
parser.add_argument("--device", type=int, default=0)
args = parser.parse_args()

model = HOJO_ASR.load_model("HojoAI/Hojo-ASR-V2", device=args.device)

# Standard transcription (default)
wav_paths = ["/path/to/audio.wav"]
res = model.run_infer(wav_paths, batch_size=args.batch_size)

# Clean mode
# res = model.run_infer(wav_paths, batch_size=args.batch_size, transcript_mode=1)

# You can also pass an SCP file or a list of encoded audio bytes.
# res = model.run_infer("test.scp", batch_size=args.batch_size)
# with open(wav_paths[0], "rb") as f:
#     res = model.run_infer([f.read()], batch_size=args.batch_size)

for val in res:
    print(val["key"], val["text"])
```

## Evaluation

### Open ASR Leaderboard · Short-form English

| Dataset | Hojo-ASR-V1.5 WER (%) ↓ | Hojo-ASR-V2 WER (%) ↓ |
| :--- | ---: | ---: |
| AMI-Cleaned | 7.26 | **6.79** |
| Earnings22-Cleaned-AA-chunked | 5.90 | **5.24** |
| GigaSpeech-Cleaned | 7.33 | **6.96** |
| SPGISpeech | **1.70** | 1.78 |
| URGENT2024 | 9.89 | **8.81** |
| Voice Arena Monsoon | 3.47 | **3.34** |
| VoxPopuli-AA-Cleaned | 2.03 | **1.76** |
| **Mean WER** | 5.37 | **4.95** |

Both models ran on NVIDIA H200 GPUs via Hugging Face Jobs with a batch size of 64.
[V2](https://huggingface.co/HojoAI/Hojo-ASR-V2/tree/d3b6e52878d869cbf0d0532c42c60c52b0ad644a) used Clean mode only for SPGISpeech.
Mean WER weights each dataset equally. Pooled throughput (total audio duration divided by total inference time) was 644.64× real time for V1.5 and 604.37× for V2.

### Additional English benchmarks

These results are excluded from the seven-dataset mean and throughput above.

| Dataset | Metric | Hojo-ASR-V1.5 | Hojo-ASR-V2 |
| :--- | :--- | ---: | ---: |
| URGENT2024-Clean | WER (%) ↓ | **4.13** | 4.20 |
| VoiceCodeBench | WER (%) ↓ | 6.11 | **5.78** |
| VoiceCodeBench | CTEM (%) ↑ | 80.36 | **86.30** |
| LibriSpeech Clean | WER (%) ↓ | **1.15** | 1.18 |
| LibriSpeech Other | WER (%) ↓ | **2.62** | 2.63 |

LibriSpeech scores come from the [V1.5 model card](https://huggingface.co/HojoAI/Hojo-ASR-V1.5) and a local evaluation of the same V2 weights used in HF Jobs.

## Roadmap

- [X] release Hojo-ASR-V1 model and inference engine
- [X] support Mandarin, English, Cantonese, and Sichuan dialect
- [X] support multi-lingual and multi-dialect ([Hojo-ASR-Multi-V1](https://huggingface.co/HojoAI/Hojo-ASR-Multi-V1))
- [X] release Hojo-ASR-V1.5 model and inference engine
- [X] release Hojo-ASR-V2 model and inference engine

## Technical report

[Hojo-ASR Technical Report (arXiv PDF)](https://arxiv.org/pdf/2612.19049)

## Commercial Support

We offer commercial support for teams integrating Hojo ASR into their products. This includes integration assistance, custom voice development, and enterprise licensing.

Contact us or email developer@hojoai.com to discuss your requirements.

## Credits

Thanks to the following open-source works:

- [Qwen](https://huggingface.co/Qwen)
- [WeNet](https://github.com/wenet-e2e/wenet)
- [WenetSpeech-Yue](https://github.com/ASLP-lab/WenetSpeech-Yue)
- [WenetSpeech-Chuan](https://github.com/ASLP-lab/WenetSpeech-Chuan)

## Licence

This project is open-sourced under the [Apache 2.0 License](LICENSE), which can be freely used for academic research, personal projects, and commercial secondary development.
