import os

# Path to the dataset folder (edit this if needed)
DATASET_DIR = "dataset"  # assumes dataset/ is in current directory

# Class names and their corresponding IDs
CLASS_MAP = {
    "cat": 0,
    "dog": 1
}

# Subfolders to process
SUBSETS = ["train", "val"]

# Supported image extensions
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

for subset in SUBSETS:
    for class_name, class_id in CLASS_MAP.items():
        folder = os.path.join(DATASET_DIR, subset, class_name)
        if not os.path.exists(folder):
            print(f"⚠️ Folder not found: {folder}")
            continue

        for file in os.listdir(folder):
            if file.lower().endswith(IMG_EXTS):
                img_path = os.path.join(folder, file)
                label_path = os.path.splitext(img_path)[0] + ".txt"

                if not os.path.exists(label_path):
                    with open(label_path, "w") as f:
                        f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
                    print(f"✅ Label created: {label_path}")
                else:
                    print(f"⏭️ Label exists: {label_path}")
