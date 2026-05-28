"""
sig_fasterrcnn.py — Faster R-CNN (ResNet-50 FPN) inference on document
images. Runs on Apple Silicon MPS when available, falls back to CPU.
Emits YOLO-format labels + annotated output images.

Configure via env vars:
    IMAGES_DIR    — folder of input images   (default: ../sample_images)
    LABELS_DIR    — output YOLO labels       (default: yolo_labels)
    PROCESSED_DIR — output annotated images  (default: processed_images)
"""

import os
import re
import cv2
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image
import numpy as np

# Folder paths (overridable via env)
folder_path           = os.environ.get("IMAGES_DIR",    "../sample_images")
output_labels_path    = os.environ.get("LABELS_DIR",    "yolo_labels")
processed_images_path = os.environ.get("PROCESSED_DIR", "processed_images")

os.makedirs(output_labels_path, exist_ok=True)
os.makedirs(processed_images_path, exist_ok=True)

# Use MPS (Metal Performance Shaders) if available for Apple Silicon
device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

# Define a custom dataset class
class ImageDataset(Dataset):
    def __init__(self, image_dir, transform=None):
        self.image_dir = image_dir
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('png', 'jpg', 'jpeg', 'bmp', 'tiff'))]
        self.transform = transform

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.image_files[idx]

# YOLO format label saver
def save_yolo_labels(output_path, image_shape, annotations):
    height, width = image_shape
    with open(output_path, 'w') as f:
        for annotation in annotations:
            label, x, y, w, h = annotation
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            f.write(f"{label} {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")

# Pretrained model: Faster R-CNN with ResNet-50
model = fasterrcnn_resnet50_fpn(pretrained=True)
model = model.to(device)
model.eval()

# Transformations
transform = T.Compose([
    T.Resize((800, 800)),
    T.ToTensor()
])

# Load dataset
image_dataset = ImageDataset(folder_path, transform=transform)
dataloader = DataLoader(image_dataset, batch_size=4, shuffle=False)

# Process images
for images, file_names in dataloader:
    images = [img.to(device) for img in images]
    outputs = model(images)

    for idx, output in enumerate(outputs):
        file_name = file_names[idx]
        img_path = os.path.join(folder_path, file_name)
        image = cv2.imread(img_path)
        height, width, _ = image.shape

        annotations = []

        # Iterate through detected objects
        for box, label, score in zip(output['boxes'], output['labels'], output['scores']):
            if score >= 0.5:  # Confidence threshold
                x1, y1, x2, y2 = box.cpu().numpy()
                w, h = x2 - x1, y2 - y1
                if label == 1:  # Assuming label 1 corresponds to "signature-like" class
                    annotations.append((0, x1, y1, w, h))  # Label 0 for signatures
                elif label == 2:  # Assuming label 2 corresponds to "date-like" class
                    annotations.append((3, x1, y1, w, h))  # Label 3 for dates

        # Save YOLO labels
        txt_filename = os.path.splitext(file_name)[0] + ".txt"
        txt_path = os.path.join(output_labels_path, txt_filename)
        save_yolo_labels(txt_path, (height, width), annotations)

        # Annotate and save the image
        for annotation in annotations:
            _, x, y, w, h = annotation
            cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
        processed_img_path = os.path.join(processed_images_path, file_name)
        cv2.imwrite(processed_img_path, image)

    print(f"Processed batch: {[os.path.basename(f) for f in file_names]}.")

print("Processing completed for all images in the folder.")
