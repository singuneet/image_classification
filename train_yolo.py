# train_yolo.py
from ultralytics import YOLO

# Train YOLOv8n-classifier
model = YOLO("yolov8n-cls.pt")

model.train(data="dataset", epochs=5, imgsz=224)

# Save and export model
model.export(format="torchscript")  # Optional: for faster inference
print("✅ YOLOv8n-classifier trained and exported.")
