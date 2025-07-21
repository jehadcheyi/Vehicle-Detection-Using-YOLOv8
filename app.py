import cv2
import gradio as gr
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import numpy as np

# Initialize YOLOv9 with tracking
model = YOLO("yolov9c.pt")  # Auto-downloads if not found

# Vehicle classes (COCO dataset IDs)
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

def detect_vehicles(input_video):
    # Create temp files
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as input_temp:
        input_path = input_temp.name
    output_path = "output.mp4"
    
    # Save uploaded video
    with open(input_path, "wb") as f:
        f.write(input_video)
    
    # Video setup
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracking variables
    vehicle_counts = defaultdict(int)
    tracked_vehicles = set()  # Stores unique vehicle IDs
    colors = {
        "car": (0, 255, 0),       # Green
        "motorcycle": (255, 255, 0), # Yellow
        "bus": (0, 0, 255),        # Red
        "truck": (255, 165, 0)     # Orange
    }
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Run tracking (persist=True for cross-frame tracking)
        results = model.track(frame, persist=True, verbose=False)
        
        # Process results
        if results[0].boxes.id is not None:  # If tracking available
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, cls, conf in zip(boxes, track_ids, clss, confs):
                if cls in VEHICLE_CLASSES:
                    label = VEHICLE_CLASSES[cls]
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Draw bounding box
                    color = colors.get(label, (0, 255, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, 
                               f"{label} {conf:.2f} ID:{track_id}",
                               (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.5, color, 2)
                    
                    # Count each vehicle only once
                    if track_id not in tracked_vehicles:
                        vehicle_counts[label] += 1
                        tracked_vehicles.add(track_id)
        
        # Display counters
        counter_text = " | ".join([f"{k}:{v}" for k, v in vehicle_counts.items()])
        cv2.putText(frame, counter_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
    
    # Release resources
    cap.release()
    out.release()
    
    # Prepare stats
    stats = {
        "total_vehicles": sum(vehicle_counts.values()),
        "by_type": dict(vehicle_counts),
        "tracked_ids": len(tracked_vehicles)
    }
    
    # Cleanup
    import os
    os.unlink(input_path)
    
    return output_path, stats

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚘 Vehicle Counter with YOLOv9 Tracking")
    
    with gr.Row():
        video_input = gr.File(label="Upload Video", file_types=["mp4"])
        with gr.Column():
            video_output = gr.Video(label="Processed Video")
            stats_output = gr.JSON(label="Vehicle Counts")
    
    gr.Examples(
        examples=[["examples/traffic1.mp4"], ["examples/traffic2.mp4"]],
        inputs=video_input,
        label="Sample Videos"
    )
    
    gr.Button("Analyze").click(
        fn=detect_vehicles,
        inputs=video_input,
        outputs=[video_output, stats_output]
    )

if __name__ == "__main__":
    demo.launch()