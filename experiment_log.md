# Tainted Pixels Reproduction

## Environment
- OS: Ubuntu 22.04
- GPU: NVIDIA Tesla V100 32GB
- NVIDIA Driver: 470.223.02
- CUDA driver support: 11.4
- Python: 3.10.6
- PyTorch: Installing

## Evaluation Metrics
- PSNR: Pixel-level image quality
- SSIM: Structural similarity
- LPIPS: Perceptual similarity

## Experiments
| Experiment | Status |
|---|---|
| GPU environment | Verified |
| PyTorch installation | In progress |
| MuseTalk inference | Pending |
| Deepfake generation | Pending |
| Protection evaluation | Pending |

## Experiment 1: First MuseTalk 1.5 Generation

Date: 2026-12-10

Environment:
- GPU: NVIDIA Tesla V100-PCIE-32GB
- PyTorch: 2.0.1+cu118
- Model: MuseTalk 1.5
- Inference mode: Normal

Input:
- Video: yongen.mp4
- Audio: yongen.wav
- Audio duration: 8 seconds

Output:
- File: results/test/v15/yongen_yongen.mp4
- Resolution: 704x1216
- Frame rate: 25 FPS
- Duration: 8 seconds
- Video codec: H.264
- Audio codec: AAC
- Generated frames: 200

Validation:
- Inference completed successfully.
- Video and audio streams verified using ffprobe.
- Output visually inspected and judged satisfactory.

Status: SUCCESS

## Experiment 2: Reusable MuseTalk Wrapper
Date: 2026-12-10

Environment:
- GPU: NVIDIA Tesla V100-PCIE-32GB
- Model: MuseTalk 1.5
- Python: 3.10

Input:
- Video: MuseTalk/data/video/yongen.mp4
- Audio: MuseTalk/data/audio/yongen.wav

Execution:
- Script: eval/forge.py
- Tool: MuseTalk
- Total inference time: 112.64 seconds

Output:
- File: results/forged/yongen_test.mp4
- Resolution: 704x1216
- Frame rate: 25 FPS
- Duration: 8 seconds
- Video codec: H.264
- Audio codec: AAC
- File size: 866932 bytes

Validation:
- Wrapper completed successfully.
- Output file exists.
- Video and audio streams verified using ffprobe.
- 200 generated frames.
Status: SUCCESS
