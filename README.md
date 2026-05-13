# Object Detection and Tracking

This project implements real-time object detection and tracking using a webcam or video file.
It uses a pre-trained YOLO model and a simple SORT-style tracker to assign tracking IDs.

## Setup

1. Create a virtual environment (recommended):

   python -m venv venv
   venv\Scripts\activate

2. Install dependencies:

   pip install -r requirements.txt

## Run

- Webcam input (auto GPU detection):

  python object_tracking.py --source 0

- Video file input:

  python object_tracking.py --source path\\to\\video.mp4

- Force CPU mode:

  python object_tracking.py --source 0 --device cpu

- Use GPU:

  python object_tracking.py --source 0 --device 0

- Skip frames for faster processing (process 1 frame per N+1):

  python object_tracking.py --source 0 --skip-frames 2

## Options

- `--source`: Video source: `0` for webcam or path to video file (default: `0`)
- `--model`: YOLO model path or name (default: `yolov8n.pt`)
- `--conf`: Confidence threshold (default: 0.35)
- `--iou`: NMS IOU threshold (default: 0.45)
- `--device`: Device: `auto` (GPU if available), `cpu`, or GPU ID like `0` (default: `auto`)
- `--classes`: One or more class IDs to detect, e.g. `--classes 0 1` for person and bicycle
- `--max-age`: Frames to keep lost tracks before deletion (default: 30)
- `--min-hits`: Minimum track hits before a track is shown (default: 2)
- `--skip-frames`: Skip N frames between detections for faster processing (default: 0)

## Display

The output window shows:
- **Bounding boxes** with tracking IDs
- **FPS**: Real-time frames per second
- **Frame time**: Time for current frame in milliseconds
- **Avg time**: Rolling average of last 30 frames
- **Tracks**: Current number of active tracks

## Notes

- The first run may download the YOLO model weights automatically.
- Press `ESC` to exit the display window.
- GPU mode is automatically used if CUDA is available; specify `--device cpu` to force CPU.
- For faster processing on CPU, use `--skip-frames` to skip frames between detections.

