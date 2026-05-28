"""
sig_opencv_tesseract.py — heuristic baseline. Uses OpenCV contour
detection + Tesseract OCR to find signature-like regions and date
strings in document images. Outputs YOLO-format labels.

Configure via env vars:
    IMAGES_DIR   — folder of input images (default: ../sample_images)
    TESSERACT    — path to tesseract binary (default: which tesseract)
"""

import cv2
import os
import re
import shutil
import numpy as np
from sklearn.cluster import DBSCAN
import pytesseract

# Configure Tesseract OCR (override with env var if installed elsewhere)
pytesseract.pytesseract.tesseract_cmd = os.environ.get(
    "TESSERACT", shutil.which("tesseract") or "/opt/homebrew/bin/tesseract"
)

# Folder path containing images — defaults to the sample_images shipped in the repo
folder_path = os.environ.get("IMAGES_DIR", "../sample_images")

# Function to detect handwritten dates
def detect_dates(text):
    date_pattern = r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b"  # Matches formats like dd/mm/yyyy or dd-mm-yy
    dates = re.findall(date_pattern, text)
    return dates

# Function to save YOLO-formatted labels
def save_yolo_labels(output_path, image_shape, annotations):
    height, width = image_shape[:2]
    with open(output_path, 'w') as f:
        for annotation in annotations:
            label, x, y, w, h = annotation
            # Normalize coordinates for YOLO format
            x_center = (x + w / 2) / width
            y_center = (y + h / 2) / height
            w_norm = w / width
            h_norm = h / height
            f.write(f"{label} {x_center} {y_center} {w_norm} {h_norm}\n")

# Function to process a single image
def process_image(image_path):
    # Load the image
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Preprocess the image
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

    # Detect contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Extract text using Tesseract OCR
    extracted_text = pytesseract.image_to_string(image, config="--psm 6")
    detected_dates = detect_dates(extracted_text)

    annotations = []

    # Detect signature-like regions based on contours
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / h
        if w * h > 1000 and 0.5 < aspect_ratio < 5:  # Adjust size and shape criteria as needed
            annotations.append((0, x, y, w, h))  # Label 0 for signatures

    # Detect date regions based on OCR text locations (simplified, needs fine-tuning)
    for match in detected_dates:
        # For simplicity, adding dummy bounding box (adjust or refine based on OCR bounding box info)
        annotations.append((3, 0, 0, 50, 20))  # Label 3 for dates (replace with actual bounding box logic)

    # Save YOLO-formatted labels
    txt_filename = os.path.splitext(os.path.basename(image_path))[0] + ".txt"
    txt_path = os.path.join("yolo_labels", txt_filename)
    os.makedirs("yolo_labels", exist_ok=True)
    save_yolo_labels(txt_path, image.shape, annotations)

    # Save the annotated image for reference
    processed_path = os.path.join("processed_images", os.path.basename(image_path))
    os.makedirs("processed_images", exist_ok=True)
    for annotation in annotations:
        label, x, y, w, h = annotation
        cv2.rectangle(image, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    cv2.imwrite(processed_path, image)

    # Log detected dates
    if detected_dates:
        print(f"Detected dates in {os.path.basename(image_path)}: {detected_dates}")
    else:
        print(f"No dates detected in {os.path.basename(image_path)}.")

# Process all images in the folder
for filename in os.listdir(folder_path):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
        image_path = os.path.join(folder_path, filename)
        print(f"Processing {filename}...")
        process_image(image_path)

print("Processing completed for all images in the folder. YOLO labels saved in 'yolo_labels' folder.")
