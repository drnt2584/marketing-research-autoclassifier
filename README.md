<p align="center">
  <img src="docs/banner.svg" alt="Marketing Research Autoclassifier — document region detection + on-device classification" width="100%">
</p>

# Marketing Research Autoclassifier

Detects and classifies four high-value regions in scanned legal / marketing-research documents — **signatures**, **initials**, **redactions**, and **handwritten dates** — using two complementary approaches and shipping both in one repo:

1. **Region detection** (`text-extractor/`) — Faster R-CNN (ResNet-50 FPN) on Apple Silicon MPS, with an OpenCV + Tesseract heuristic baseline for comparison.
2. **On-device classification** (`MarketingAsset_Classifier/` + `models/`) — Apple Create ML image classifier exported to a 66 KB `.mlmodel` ready for Vision / Core ML on macOS and iOS.

Trained on **2,765 public document images** (NIST, US GSA leases, tobacco-litigation archives) with **9,214 COCO-format annotations** across the 4 classes.

---

## Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="Two-pipeline architecture" width="100%">
</p>

## Sample Output

<p align="center">
  <img src="docs/annotation-preview.svg" alt="Annotated sample document" width="100%">
</p>

---

## Repository Layout

```
marketing-research-autoclassifier/
├── text-extractor/                         Region-detection pipeline
│   ├── sig_fasterrcnn.py                   Faster R-CNN (PyTorch / MPS)
│   ├── sig_opencv_tesseract.py             OpenCV + Tesseract heuristic baseline
│   ├── categories.txt                      4-class taxonomy
│   ├── image_ids.csv                       Master image registry (2,765 entries)
│   ├── train.csv / test.csv                COCO splits with normalised bboxes
│   └── (images/, processed_images/, yolo_labels/, newtest/ — gitignored, ~766 MB)
│
├── MarketingAsset_Classifier/              Create ML project metadata
│
├── models/
│   └── marketingasset_classifier.mlmodel   Trained Core ML classifier (66 KB)
│
├── sample_images/                          15 representative images, ~5 MB
│   ├── nist_*.png                          NIST Special Database scans
│   ├── gsa_*.png                           US GSA lease documents
│   ├── redacted_lease_sample.png           with visible redactions
│   └── X_*.jpeg                            misc tobacco-archive samples
│
├── combined_coco.json                      Full COCO annotations (3.8 MB)
└── docs/                                   Banner + architecture SVGs
```

## The Four Classes

| ID | Class | Why it matters |
|---|---|---|
| 1 | **signature** | Most commercially valuable — proves execution / authority. |
| 2 | **initials** | Page-level acknowledgement — every lease has dozens. |
| 3 | **redaction** | Privacy / compliance flag — needs review before any further processing. |
| 4 | **date** | Handwritten dates next to signatures — needed for chronology + audit trail. |

## Two Pipelines, One Taxonomy

| | Heuristic baseline | Faster R-CNN | Create ML classifier |
|---|---|---|---|
| **File** | `sig_opencv_tesseract.py` | `sig_fasterrcnn.py` | `models/marketingasset_classifier.mlmodel` |
| **Approach** | OpenCV contours + Tesseract OCR | Pretrained Faster R-CNN ResNet-50 FPN | Apple Create ML image classifier |
| **Hardware** | CPU | Apple Silicon GPU (MPS) | Apple Silicon NPU |
| **Strength** | No model weights needed | Detects + localises | Tiny (~66 KB), runs on iPhone |
| **Weakness** | False-positive prone | Needs Python + PyTorch | Classifies, doesn't localise |

The heuristic was built first as a "is this even doable" sanity check; the Faster R-CNN replaced it once the heuristic's false-positive rate plateaued; the Create ML model was added for on-device deployment to a macOS app.

## Quick Start

```bash
git clone https://github.com/drnt2584/marketing-research-autoclassifier.git
cd marketing-research-autoclassifier

# 1. Set up Python env
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install tesseract               # macOS — needed for the heuristic baseline

# 2. Run the heuristic baseline on the sample images
cd text-extractor
python sig_opencv_tesseract.py
# → writes YOLO labels to yolo_labels/, annotated images to processed_images/

# 3. Run the deep-learning detector (downloads Faster R-CNN weights on first run)
python sig_fasterrcnn.py
```

Point either script at your own image folder via env var:

```bash
IMAGES_DIR=/path/to/my/scans python sig_fasterrcnn.py
```

## Using the Core ML Model

The classifier ships at `models/marketingasset_classifier.mlmodel` (~66 KB). Add to an Xcode project and use Vision / NaturalLanguage to classify crops on-device — no Python or cloud round-trip required.

```swift
let model = try VNCoreMLModel(for: marketingasset_classifier(configuration: .init()).model)
let request = VNCoreMLRequest(model: model) { request, _ in
    // request.results contains VNClassificationObservations
}
```

---

## Data

- **NIST images** — NIST Special Database 19 (publicly released forms).
- **GSA images** — US General Services Administration lease documents (FOIA / publicly released, some redacted).
- **Tobacco-litigation images** — UCSF Industry Documents Library (public).

All sources are public-domain or otherwise unrestricted for research use. The 766 MB bulk image set is gitignored to keep the repo lightweight — re-download the originals from the public archives above, or work from the 15 representative samples that ship in `sample_images/`.

See [`PORTFOLIO.md`](./PORTFOLIO.md) for the recruiter-facing case study.
