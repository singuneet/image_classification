import time
import torch
import torchvision.transforms as transforms
from torchvision import models
import torch.nn as nn
from PIL import Image
from ultralytics import YOLO

# Load sample image
img_path = 'sample.jpg'
image = Image.open(img_path).convert("RGB")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# Inference for ResNet
def infer_resnet():
    model = models.resnet18(weights=None)  # Do not load default weights
    model.fc = nn.Linear(model.fc.in_features, 2)  # Match the 2-class output

    model.load_state_dict(torch.load('models/resnet18.pth'))
    model.eval()

    input_tensor = transform(image).unsqueeze(0)

    start = time.time()
    with torch.no_grad():
        output = model(input_tensor)
    end = time.time()

    print(f"[ResNet] Inference time: {(end - start)*1000:.2f} ms")
    print(f"[ResNet] Output: {output.argmax().item()}")

# Inference for EfficientNet
def infer_efficientnet():
    model = models.efficientnet_b0(weights=None)  # Don't load default weights
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)  # Match 2-class output

    model.load_state_dict(torch.load('models/efficientnet_b0.pth'))
    model.eval()

    input_tensor = transform(image).unsqueeze(0)

    start = time.time()
    with torch.no_grad():
        output = model(input_tensor)
    end = time.time()

    print(f"[EfficientNet] Inference time: {(end - start)*1000:.2f} ms")
    print(f"[EfficientNet] Output: {output.argmax().item()}")

# Inference for YOLO
def infer_yolo():
    model = YOLO('models/yolov8n.pt')  # or your trained YOLO model

    start = time.time()
    results = model('sample.jpg')  # This returns a list
    end = time.time()

    result = results[0]  # Access first result

    print(result.verbose())
       # Print detection info
    # result.show()      # Optional: show image with boxes

    print(f"[YOLO] Inference time: {(end - start)*1000:.2f} ms")

if __name__ == "__main__":
    print("Running inference for all models...\n")
    infer_resnet()
    infer_efficientnet()
    infer_yolo()
