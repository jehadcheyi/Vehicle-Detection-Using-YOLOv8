import cv2
import gradio as gr
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import os
from moviepy.editor import VideoFileClip

# Initialize YOLOv9 with tracking
model = YOLO("yolov9c.pt")  # Auto-downloads if not found

# Vehicle classes (COCO dataset IDs)
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

def convert_to_mp4(input_path):
    """Convert any video to MP4 using moviepy"""
    temp_mp4 = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    clip = VideoFileClip(input_path)
    clip.write_videofile(temp_mp4, codec="libx264", audio=False, threads=4)
    return temp_mp4

def detect_vehicles(input_video_path):
    # Validate input
    if not input_video_path:
        raise gr.Error("No file uploaded!")
    
    # Convert to MP4 if needed
    if not input_video_path.lower().endswith('.mp4'):
        input_path = convert_to_mp4(input_video_path)
        needs_cleanup = True
    else:
        input_path = input_video_path
        needs_cleanup = False
    
    # Output setup
    output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    
    # Video processing
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracking variables
    vehicle_counts = defaultdict(int)
    tracked_vehicles = set()
    colors = {
        "car": (0, 255, 0),
        "motorcycle": (255, 255, 0),
        "bus": (0, 0, 255),
        "truck": (255, 165, 0)
    }
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Tracking
        results = model.track(frame, persist=True, verbose=False)
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            clss = results[0].boxes.cls.cpu().numpy().astype(int)
            
            for box, track_id, cls in zip(boxes, track_ids, clss):
                if cls in VEHICLE_CLASSES:
                    label = VEHICLE_CLASSES[cls]
                    x1, y1, x2, y2 = map(int, box)
                    
                    # Draw bounding box
                    color = colors.get(label, (0, 255, 0))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} ID:{track_id}", (x1, y1-10), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    # Count unique vehicles
                    if track_id not in tracked_vehicles:
                        vehicle_counts[label] += 1
                        tracked_vehicles.add(track_id)
        
        # Display counters
        counter_text = " | ".join([f"{k}:{v}" for k, v in vehicle_counts.items()])
        cv2.putText(frame, counter_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        out.write(frame)
    
    # Cleanup
    cap.release()
    out.release()
    if needs_cleanup:
        os.unlink(input_path)
    
    return output_path, dict(vehicle_counts)

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft(), title="🚗 Smart Traffic Analyzer") as demo:
    gr.Markdown("""
    # 🚦 Vehicle Detection System
    *Upload any video format (MP4, MOV, AVI, etc.)*
    """)
    
    with gr.Row():
        video_input = gr.File(
            label="Upload Traffic Video",
            file_types=["video"],
            type="filepath"
        )
        with gr.Column():
            video_output = gr.Video(label="Processed Video", format="mp4")
            stats_output = gr.JSON(label="Vehicle Counts")
    
    gr.Examples(
        examples=[
            ["examples/example1.mp4"],
            ["examples/example2.mp4"]
        ],
        inputs=video_input,
        label="Try Example Videos"
    )
    
    gr.Button("Analyze Traffic", variant="primary").click(
        fn=detect_vehicles,
        inputs=video_input,
        outputs=[video_output, stats_output]
    )

if __name__ == "__main__":
    demo.launch()