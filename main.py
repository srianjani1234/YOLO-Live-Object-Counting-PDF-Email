from ultralytics import YOLO
model = YOLO("yolov8n.pt")   


results = model.train(
    data="config.yaml",   
    epochs=3,             
    imgsz=640,            
    batch=16              
)

# yolo train data=config.yaml model=yolov8n.pt epochs=5 imgsz=640

