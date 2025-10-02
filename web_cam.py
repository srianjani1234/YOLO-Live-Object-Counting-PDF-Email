from ultralytics import YOLO

# Load your trained model
model = YOLO(r"C:\Users\Srianjani\runs\detect\train3\weights\best.pt")

# Run live detection (0 = default webcam)
# Press 'q' in the video window to exit
model.predict(
    source=0,      # webcam
    show=True,     # show window with detections
    conf=0.1,      # lower confidence threshold
    stream=False   # keep continuous live feed
)
