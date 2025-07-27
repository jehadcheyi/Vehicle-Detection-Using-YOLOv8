import cv2
import gradio as gr
from ultralytics import YOLO
import tempfile
import os
import numpy as np
from collections import defaultdict

# Fix Ultralytics config warning
os.environ['YOLO_CONFIG_DIR'] = os.path.expanduser('~/.config/Ultralytics')
os.makedirs(os.environ['YOLO_CONFIG_DIR'], exist_ok=True)

# Initialize YOLOv9 (will auto-create config)
model = YOLO("yolov11s.pt")

# Vehicle classes (COCO IDs)
VEHICLE_CLASSES = {
    2: ("car", (0, 255, 0)),
    3: ("motorcycle", (0, 255, 255)),
    5: ("bus", (0, 0, 255)),
    7: ("truck", (255, 165, 0))
}

def process_video(input_video):
    """Handle video processing with fallback for non-MP4"""
    # Create temp files
    input_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    output_path = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    
    # Save uploaded file
    with open(input_path, 'wb') as f:
        if isinstance(input_video, str):
            # Gradio example file (path)
            with open(input_video, 'rb') as src:
                f.write(src.read())
        else:
            # Gradio uploaded file (bytes)
            f.write(input_video)
    
    # Convert to MP4 if needed (using OpenCV fallback)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise gr.Error("Unsupported video format. Please upload MP4, AVI, or MOV")
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Prepare output
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracking variables
    vehicle_counts = defaultdict(int)
    tracked_ids = set()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run tracking
        results = model.track(frame, persist=True, verbose=False)
        
        # Process detections
        if results[0].boxes.id is not None:
            for box, cls, track_id in zip(
                results[0].boxes.xyxy.cpu().numpy(),
                results[0].boxes.cls.cpu().numpy().astype(int),
                results[0].boxes.id.cpu().numpy().astype(int)
            ):
                if cls in VEHICLE_CLASSES:
                    label, color = VEHICLE_CLASSES[cls]
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} #{track_id}", (x1, y1-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Count unique vehicles
                    if track_id not in tracked_ids:
                        vehicle_counts[label] += 1
                        tracked_ids.add(track_id)
        
        # Display counter
        counter_text = " | ".join(f"{k}:{v}" for k,v in vehicle_counts.items())
        cv2.putText(frame, counter_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    os.unlink(input_path)
    
    return output_path, dict(vehicle_counts)

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚗 Vehicle Detection (No MoviePy Required)")
    
    with gr.Row():
        video_input = gr.File(label="Upload Video", file_types=[".mp4", ".avi", ".mov"])
        with gr.Column():
            video_output = gr.Video(label="Processed MP4")
            stats_output = gr.JSON(label="Vehicle Count")
    
    gr.Examples(
        examples=[["examples/example2.mp4"]],
        inputs=video_input
    )
    
    gr.Button("Analyze").click(
        fn=process_video,
        inputs=video_input,
        outputs=[video_output, stats_output]
    )

if __name__ == "__main__":
    demo.launch()