# train_resnet.py
import os
import torch
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
from torch import nn, optim
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Params
BATCH_SIZE = 32
EPOCHS = 5
IMG_SIZE = 224
NUM_CLASSES = 2
MODEL_SAVE_PATH = "models/resnet18.pth"

# Data loaders
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

train_data = datasets.ImageFolder("datasets/dataset/train", transform=transform)
valid_data = datasets.ImageFolder("datasets/dataset/valid", transform=transform)

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE)

# Model
model = models.resnet18(weights="DEFAULT")
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model = model.to(device)

# Train
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

print("🔁 Training ResNet18...")
for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for inputs, labels in tqdm(train_loader):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {running_loss:.4f}")

torch.save(model.state_dict(), MODEL_SAVE_PATH)
print(f"✅ ResNet18 saved to {MODEL_SAVE_PATH}")
