import cv2
import torch
import gradio as gr
from ultralytics import YOLO
import os
import time
from collections import defaultdict

# Load YOLOv8 Model
model = YOLO("yolov8n.pt")  # or yolov8s.pt, yolov8m.pt for better accuracy

# Vehicle classes to count (using COCO class names)
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
VEHICLE_NAMES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

def detect_vehicles(input_video):
    input_video_path = "input_video.mp4"
    output_video_path = "output_video.mp4"
    
    # Save uploaded video
    with open(input_video_path, "wb") as f:
        f.write(input_video)
    
    # Open input video
    cap = cv2.VideoCapture(input_video_path)
    
    # Get video properties
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Define VideoWriter
    out = cv2.VideoWriter(output_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))
    
    # Initialize counters and metrics
    frame_count = 0
    start_time = time.time()
    vehicle_counts = defaultdict(int)
    max_vehicles_in_frame = 0
    
    # For frame skipping (to improve performance)
    frame_skip = 2  # process every 2nd frame
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Skip frames if needed for performance
        if frame_count % frame_skip != 0:
            out.write(frame)
            continue
            
        # Run YOLOv8 inference
        results = model(frame)
        
        current_frame_vehicles = 0
        
        # Draw bounding boxes and count vehicles
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])  
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                if cls in VEHICLE_CLASSES:
                    current_frame_vehicles += 1
                    vehicle_counts[cls] += 1
                    
                    # Draw bounding box
                    color = (0, 255, 0)  # green
                    if cls == 3:  # motorcycle
                        color = (0, 255, 255)  # yellow
                    elif cls == 5:  # bus
                        color = (255, 0, 0)  # red
                    elif cls == 7:  # truck
                        color = (255, 165, 0)  # orange
                        
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{VEHICLE_NAMES[cls]} {conf:.2f}", 
                               (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                               0.5, color, 2)
        
        # Update max vehicles count
        if current_frame_vehicles > max_vehicles_in_frame:
            max_vehicles_in_frame = current_frame_vehicles
            
        # Add frame counter and vehicle count to video
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Vehicles: {current_frame_vehicles}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Write to output video
        out.write(frame)
    
    # Calculate processing time
    processing_time = time.time() - start_time
    
    # Release resources
    cap.release()
    out.release()
    
    # Prepare statistics
    total_vehicles = sum(vehicle_counts.values())
    stats = {
        "total_frames": total_frames,
        "processing_time": f"{processing_time:.2f} seconds",
        "fps": f"{total_frames/processing_time:.2f}",
        "total_vehicles": total_vehicles,
        "max_vehicles_in_frame": max_vehicles_in_frame,
        "vehicle_breakdown": {VEHICLE_NAMES[k]: v for k, v in vehicle_counts.items()}
    }
    
    return output_video_path, stats

# Clear function
def clear():
    return None, None, None

# Gradio UI
with gr.Blocks(title="🚦 Smart Traffic Analyzer") as demo:
    gr.Markdown("""
    # 🚗 Vehicle Detection & Traffic Analysis
    ### Powered by YOLOv8 Computer Vision
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Upload Video")
            input_video = gr.File(label="Select video file", type="binary", file_types=["mp4", "avi", "mov"])
            gr.Markdown("""
            **Instructions:**
            1. Upload a video file (MP4, AVI, MOV)
            2. Click 'Analyze Traffic'
            3. View results and statistics
            """)
            
        with gr.Column(scale=2):
            output_video = gr.Video(label="Processed Video", interactive=False)
            stats_output = gr.JSON(label="Analysis Results")
    
    with gr.Row():
        process_btn = gr.Button("🚦 Analyze Traffic", variant="primary")
        clear_btn = gr.Button("🧹 Clear", variant="secondary")
    
    # Examples
    gr.Markdown("### Example Videos")
    gr.Examples(
        examples=[
            os.path.join(os.path.dirname(__file__), "example1.mp4"),
            os.path.join(os.path.dirname(__file__), "example2.mp4")
        ],
        inputs=input_video,
        outputs=[output_video, stats_output],
        fn=detect_vehicles,
        cache_examples=True
    )
    
    # Footer
    gr.Markdown("""
    ---
    *Note: Processing time depends on video length and hardware. For better accuracy, consider using YOLOv8m or YOLOv8l models.*
    """)
    
    # Custom CSS
    demo.css = """
    .gradio-container {
        max-width: 1200px !important;
    }
    .gradio-header {
        padding: 20px !important;
        background: linear-gradient(90deg, #1a2a6c, #b21f1f, #fdbb2d);
        color: white !important;
        border-radius: 8px 8px 0 0;
    }
    #component-0 {
        border-radius: 0 0 8px 8px;
    }
    .json-container {
        background: #f8f9fa !important;
        padding: 15px !important;
        border-radius: 8px !important;
        margin-top: 10px !important;
    }
    """
    
    # Button actions
    process_btn.click(
        fn=detect_vehicles,
        inputs=input_video,
        outputs=[output_video, stats_output]
    )
    
    clear_btn.click(
        fn=clear,
        inputs=[],
        outputs=[input_video, output_video, stats_output]
    )

# Launch Gradio
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        favicon_path="favicon.ico"
    )