# Performance Guide

## Current Issue: CPU-Only PyTorch
Your system has PyTorch CPU-only (`2.11.0+cpu`), which makes inference very slow.

## Solution 1: Install GPU PyTorch (RECOMMENDED)

### Prerequisites
- NVIDIA GPU with CUDA compute capability 3.7 or higher (most modern GPUs)
- NVIDIA CUDA driver installed

### Install
Run the included setup script:
```
setup_gpu.bat
```

Or manually:
```
venv\Scripts\activate
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
python -m pip install --upgrade ultralytics
```

Expected speedup: **10-50x faster** depending on GPU.

---

## Solution 2: CPU Optimization (if no GPU available)

### Use Frame Skipping
Skip frames between detections to reduce computation:

```
python object_tracking.py --source 0 --skip-frames 2
```

- `--skip-frames 1`: Process every 2nd frame (~2x faster)
- `--skip-frames 2`: Process every 3rd frame (~3x faster)
- `--skip-frames 4`: Process every 5th frame (~5x faster)

### Use Lighter Model
YOLO models by speed (fastest to slowest):
- `yolov8n.pt` (nano) - Current, ~80-100ms per frame on CPU
- `yolov8s.pt` (small) - ~150-200ms per frame on CPU

Example:
```
python object_tracking.py --source 0 --model yolov8n.pt --skip-frames 3
```

### Lower Confidence & IOU
Fewer post-processing operations:
```
python object_tracking.py --source 0 --conf 0.5 --iou 0.5 --skip-frames 2
```

---

## Performance Comparison

### Expected FPS (approximate)

| Configuration | GPU (RTX 3060) | CPU (Ryzen 5) |
|---|---|---|
| YOLOv8n, no skip | 30-60 FPS | 8-15 FPS |
| YOLOv8n, skip-frames 2 | N/A | 20-30 FPS |
| YOLOv8n, skip-frames 4 | N/A | 35-45 FPS |

---

## Diagnostics

Check your setup:
```
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name() if torch.cuda.is_available() else \"CPU only\"}')"
```

---

## Recommended Starting Commands

**For GPU:**
```
python object_tracking.py --source 0
```

**For CPU (without GPU PyTorch):**
```
python object_tracking.py --source 0 --skip-frames 3 --conf 0.5
```

This gives ~20-30 FPS on modern CPUs.
