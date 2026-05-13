import argparse
import sys

try:
    import cv2
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "cv2 is missing. Activate your virtual environment and install required packages with:\n"
        "  python -m pip install -r requirements.txt\n"
        "or\n"
        "  python -m pip install opencv-python\n"
        f"(current interpreter: {sys.executable})"
    ) from exc

import numpy as np
from ultralytics import YOLO


class Track:
    def __init__(self, track_id, bbox):
        self.id = track_id
        self.bbox = np.array(bbox, dtype=np.float32)
        self.hits = 1
        self.age = 0
        self.time_since_update = 0
        self.last_bbox = np.array(bbox, dtype=np.float32)

    def predict(self):
        self.age += 1
        self.time_since_update += 1
        return self.bbox

    def update(self, bbox):
        self.last_bbox = self.bbox.copy()
        self.bbox = np.array(bbox, dtype=np.float32)
        self.hits += 1
        self.time_since_update = 0


class SimpleSORT:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.next_id = 1
        self.tracks = []

    @staticmethod
    def iou(bb_test, bb_gt):
        xx1 = np.maximum(bb_test[0], bb_gt[0])
        yy1 = np.maximum(bb_test[1], bb_gt[1])
        xx2 = np.minimum(bb_test[2], bb_gt[2])
        yy2 = np.minimum(bb_test[3], bb_gt[3])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        area1 = (bb_test[2] - bb_test[0]) * (bb_test[3] - bb_test[1])
        area2 = (bb_gt[2] - bb_gt[0]) * (bb_gt[3] - bb_gt[1])
        union = area1 + area2 - inter
        return inter / union if union > 0 else 0

    def associate_detections_to_tracks(self, detections):
        if len(self.tracks) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0,), dtype=int)

        iou_matrix = np.zeros((len(detections), len(self.tracks)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, trk in enumerate(self.tracks):
                iou_matrix[d, t] = self.iou(det, trk.bbox)

        matched_indices = []
        unmatched_detections = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))

        while True:
            if iou_matrix.size == 0:
                break
            d, t = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            if iou_matrix[d, t] < self.iou_threshold:
                break
            matched_indices.append([d, t])
            unmatched_detections.remove(d)
            unmatched_tracks.remove(t)
            iou_matrix[d, :] = -1
            iou_matrix[:, t] = -1

        return np.array(matched_indices, dtype=int), np.array(unmatched_detections, dtype=int), np.array(unmatched_tracks, dtype=int)

    def update(self, detections):
        for track in self.tracks:
            track.predict()

        matched, unmatched_dets, unmatched_trks = self.associate_detections_to_tracks(detections)

        for m in matched:
            det_idx, trk_idx = m
            self.tracks[trk_idx].update(detections[det_idx])

        for idx in unmatched_dets:
            self.tracks.append(Track(self.next_id, detections[idx]))
            self.next_id += 1

        for idx in unmatched_trks[::-1]:
            self.tracks[idx].time_since_update += 1
            if self.tracks[idx].time_since_update > self.max_age:
                self.tracks.pop(idx)

        outputs = []
        for track in self.tracks:
            if track.time_since_update == 0 and track.hits >= self.min_hits:
                outputs.append([*track.bbox.tolist(), track.id])
        return np.array(outputs) if outputs else np.empty((0, 5), dtype=float)


def draw_boxes(frame, tracks, labels):
    """Draw bounding boxes on frame with tracking IDs."""
    if len(tracks) == 0:
        return frame
    
    if len(tracks.shape) != 2 or tracks.shape[1] < 5:
        return frame
    
    for idx, bbox in enumerate(tracks):
        if len(bbox) < 5:
            continue
        x1, y1, x2, y2, track_id = bbox[0], bbox[1], bbox[2], bbox[3], bbox[4]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Validate coordinates
        if x1 >= x2 or y1 >= y2:
            continue
        
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"ID {int(track_id)}"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame


def draw_raw_detections(frame, detections):
    """Draw raw YOLO detections (untracked) with confidence scores."""
    if len(detections) == 0:
        return frame
    
    for det in detections:
        if len(det) < 4:
            continue
        x1, y1, x2, y2 = int(det[0]), int(det[1]), int(det[2]), int(det[3])
        
        # Validate coordinates
        if x1 >= x2 or y1 >= y2:
            continue
        
        color = (255, 0, 0)  # Blue for raw detections
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
        cv2.putText(frame, "Detect", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    return frame


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument("--source", default="0", help="Video source: 0 for webcam or path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained YOLO model")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IOU threshold")
    parser.add_argument("--classes", nargs="*", type=int, help="Filter by class ids (e.g. 0 for person)")
    parser.add_argument("--max-age", type=int, default=30, help="Maximum age of lost tracks")
    parser.add_argument("--min-hits", type=int, default=2, help="Minimum hits before track is displayed")
    parser.add_argument("--device", default="auto", help="Device: 'auto' (GPU if available), 'cpu', or '0'/'1' for GPU")
    parser.add_argument("--skip-frames", type=int, default=0, help="Skip N frames between detections (0=every frame)")
    parser.add_argument("--debug", action="store_true", help="Show detection statistics and raw detections")
    parser.add_argument("--show-detections", action="store_true", help="Show raw YOLO detections (blue boxes)")
    return parser.parse_args()


def main():
    import time
    import torch
    
    args = parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {args.source}")

    # Auto-detect device
    if args.device == "auto":
        device = "0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    # Warn if CPU-only PyTorch
    if "cpu" in str(torch.__version__).lower():
        print("⚠️  WARNING: PyTorch CPU-only detected. GPU inference will be MUCH faster.")
        print("   To install GPU PyTorch (NVIDIA CUDA):")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        print("   Then reinstall: pip install ultralytics")
        print()
    
    print(f"Device: {device} | PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")

    model = YOLO(args.model)
    tracker = SimpleSORT(max_age=args.max_age, min_hits=args.min_hits, iou_threshold=args.iou)

    print("Starting detection and tracking. Press ESC to exit.")
    print(f"Model: {args.model} | Device: {device} | Skip frames: {args.skip_frames}")
    if device == "cpu" and args.skip_frames == 0:
        print("💡 Tip: Use --skip-frames 2-5 for faster CPU processing")

    frame_count = 0
    detection_count = 0
    fps_time = time.time()
    frame_times = []
    max_detections = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            frame_start = time.time()

            # Skip frames if requested
            if args.skip_frames > 0 and frame_count % (args.skip_frames + 1) != 0:
                tracked_objects = tracker.update(np.empty((0, 4), dtype=np.float32))
                display_frame = draw_boxes(frame, tracked_objects, None)
            else:
                image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = model(image, conf=args.conf, iou=args.iou, classes=args.classes, device=device, verbose=False)

                detections = []
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        if conf < args.conf:
                            continue
                        detections.append([x1, y1, x2, y2])

                detections = np.array(detections, dtype=np.float32) if detections else np.empty((0, 4), dtype=np.float32)
                tracked_objects = tracker.update(detections)
                
                detection_count += len(detections)
                max_detections = max(max_detections, len(detections))
                
                # Debug: print detection info every 30 frames
                if args.debug and frame_count % 30 == 0:
                    print(f"Frame {frame_count}: {len(detections)} detections, {len(tracker.tracks)} active tracks, {len(tracked_objects)} displayed tracks")
                
                display_frame = draw_boxes(frame, tracked_objects, None)
                
                # Show raw detections if requested
                if args.show_detections:
                    display_frame = draw_raw_detections(display_frame, detections)

            frame_time = time.time() - frame_start
            frame_times.append(frame_time)
            if len(frame_times) > 30:
                frame_times.pop(0)

            # Calculate FPS
            elapsed = time.time() - fps_time
            if elapsed > 0:
                current_fps = frame_count / elapsed if frame_count > 0 else 0
                avg_frame_time = np.mean(frame_times) * 1000 if frame_times else 0
                status_text = f"FPS: {current_fps:.1f} | Frame: {frame_time*1000:.1f}ms | Avg: {avg_frame_time:.1f}ms | Tracks: {len(tracker.tracks)} | Det: {len(detections)}"
                cv2.putText(display_frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Show detection mode indicator
                mode_text = "MODE: Raw+Track" if args.show_detections else "MODE: Track Only"
                cv2.putText(display_frame, mode_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 1)

            cv2.imshow("Object Detection and Tracking", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    except KeyboardInterrupt:
        print("\n\nInterrupted by user (Ctrl+C)")

    print(f"\nTotal frames processed: {frame_count}")
    print(f"Total detections: {detection_count}")
    print(f"Max detections per frame: {max_detections}")
    print(f"Average detections per frame: {detection_count / frame_count if frame_count > 0 else 0:.2f}")
    if frame_count > 0:
        print(f"Average FPS: {frame_count / (time.time() - fps_time):.2f}")
    cap.release()
    cv2.destroyAllWindows()




if __name__ == "__main__":
    main()
