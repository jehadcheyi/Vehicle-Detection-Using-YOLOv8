import cv2
import gradio as gr
from ultralytics import YOLO
import os
import time
from collections import defaultdict
import tempfile

# Initialize YOLOv9 model (auto-downloads on first run)
model = YOLO("yolov9c.pt")  # Best balance of speed/accuracy

# Vehicle classes to detect (COCO dataset IDs)
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

def detect_vehicles(input_video):
    # Create temporary files
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as input_temp:
        input_path = input_temp.name
    output_path = "output.mp4"
    
    # Save uploaded video
    with open(input_path, "wb") as f:
        f.write(input_video)
    
    # Video capture setup
    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Video writer setup
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracking variables
    vehicle_counts = defaultdict(int)
    processing_times = []
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        start_time = time.time()
        
        # Run inference
        results = model(frame, verbose=False)
        
        # Process detections
        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls in VEHICLE_CLASSES:
                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = float(box.conf[0])
                    label = VEHICLE_CLASSES[cls]
                    
                    color = (0, 255, 0)  # Default green
                    if label == "bus": color = (0, 0, 255)  # Red
                    elif label == "truck": color = (255, 165, 0)  # Orange
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, 
                               f"{label} {conf:.2f}",
                               (x1, y1 - 10),
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.5, color, 2)
                    
                    vehicle_counts[label] += 1
        
        # Calculate FPS
        processing_times.append(time.time() - start_time)
        fps_text = f"FPS: {1/(sum(processing_times[-10:]))/len(processing_times[-10:]):.1f}"
        cv2.putText(frame, fps_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        out.write(frame)
    
    # Release resources
    cap.release()
    out.release()
    
    # Prepare statistics
    stats = {
        "total_frames": len(processing_times),
        "average_fps": round(1/(sum(processing_times)/len(processing_times)), 1),
        "vehicle_counts": dict(vehicle_counts),
        "processing_time": f"{sum(processing_times):.2f} seconds"
    }
    
    # Cleanup
    os.unlink(input_path)
    
    return output_path, stats

# Gradio interface
with gr.Blocks(title="🚦 YOLOv9 Vehicle Detection") as demo:
    gr.Markdown("""
    # 🚗 YOLOv9 Vehicle Detection System
    ### Real-time traffic analysis with computer vision
    """)
    
    with gr.Row():
        with gr.Column():
            video_input = gr.File(label="Upload Traffic Video", type="binary")
            gr.Examples(
                examples=[
                    os.path.join("examples", "highway_traffic.mp4"),
                    os.path.join("examples", "city_intersection.mp4")
                ],
                inputs=video_input,
                label="Example Videos"
            )
            
        with gr.Column():
            video_output = gr.Video(label="Processed Video")
            stats_output = gr.JSON(label="Detection Statistics")
    
    process_btn = gr.Button("🚀 Process Video", variant="primary")
    clear_btn = gr.Button("🔄 Clear Results")
    
    process_btn.click(
        fn=detect_vehicles,
        inputs=video_input,
        outputs=[video_output, stats_output]
    )
    
    clear_btn.click(
        fn=lambda: [None, None, None],
        outputs=[video_input, video_output, stats_output]
    )

if __name__ == "__main__":
    # Create examples directory if not exists
    os.makedirs("examples", exist_ok=True)
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True
    )