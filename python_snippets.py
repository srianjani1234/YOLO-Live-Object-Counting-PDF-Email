import os
from collections import Counter

# Path to your YOLO labels folder
labels_path = r"C:/Users/Srianjani/OneDrive/Desktop/Yolo/data/labels/train"

class_counts = Counter()

# Loop through all .txt files
for file in os.listdir(labels_path):
    if file.endswith(".txt"):
        with open(os.path.join(labels_path, file), "r") as f:
            for line in f:
                parts = line.strip().split()
                if parts:  # avoid empty lines
                    class_id = int(parts[0])
                    class_counts[class_id] += 1

# Print results
print("Class distribution in labels:")
for cls_id, count in class_counts.items():
    print(f"Class {cls_id}: {count} objects")

# If you want to map IDs to names
names = ["Water Bottle","Mobile Phone"]
for cls_id, count in class_counts.items():
    print(f"{names[cls_id]} ({cls_id}): {count} objects")
