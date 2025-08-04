import os
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image
import torchvision.transforms as transforms
from tqdm import tqdm

# Settings
output_root = "dataset"
classes_to_keep = [3, 5]  # 3 = cat, 5 = dog
class_names = {3: "cat", 5: "dog"}
images_per_class = 300

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Helper
def save_split(split="train", train=True):
    dataset = CIFAR10(root=".", train=train, download=True, transform=transform)
    counter = {k: 0 for k in classes_to_keep}

    for img, label in tqdm(dataset):
        if label in classes_to_keep:
            class_name = class_names[label]
            save_path = os.path.join(output_root, split, class_name)
            os.makedirs(save_path, exist_ok=True)

            count = counter[label]
            if count >= images_per_class:
                continue

            save_image(img, f"{save_path}/{count}.png")
            counter[label] += 1

        # Stop early if we got enough images
        if all([counter[l] >= images_per_class for l in classes_to_keep]):
            break

# Run
save_split("train", train=True)
save_split("valid", train=False)

print("✅ Sample dataset ready at ./dataset/")
