# Portfolio Case Study — Marketing Research Autoclassifier

**Author:** Dr Nick  •  **Domain:** Document intelligence / legal-doc processing  •  **Stack:** PyTorch · Faster R-CNN · OpenCV · Tesseract OCR · Apple Create ML / Core ML

---

## Problem

Marketing-research and legal-ops teams routinely process thousands of scanned PDFs — leases, contracts, executed agreements, survey instruments. Four regions matter operationally:

1. **Signatures** — proves execution; gates downstream workflow.
2. **Initials** — page-level acknowledgements; needed for compliance audit.
3. **Redactions** — privacy markers that require review before any further sharing.
4. **Handwritten dates** — chronological reference next to signatures.

Manual triage of these four regions at scale is expensive, slow, and inconsistent. The brief: **build a vision system that finds all four classes**, fast and at low cost, with a deployment path that works on-device for privacy-sensitive cases.

## Approach

Three models, one taxonomy. Each model added when the previous one's limitation became operational.

**1. Heuristic baseline (`sig_opencv_tesseract.py`).** OpenCV Canny edges → contour extraction → aspect-ratio + area filter for signature-shaped blobs; Tesseract OCR pass to find date-string regions via regex. Built first to establish whether the problem is even tractable on raw scanned PDFs without any model weights. Verdict: yes — but false-positive rate is high on noisy scans.

**2. Faster R-CNN ResNet-50 FPN (`sig_fasterrcnn.py`).** Pretrained torchvision detector on Apple Silicon's Metal Performance Shaders (MPS) backend. Replaces the heuristic when localisation precision matters. Outputs YOLO-format bounding boxes ready for downstream training pipelines.

**3. Apple Create ML image classifier (`models/marketingasset_classifier.mlmodel`).** Trained on cropped regions for the same 4-class taxonomy. Exports to a 66 KB Core ML model that runs on-device via Vision — no Python, no cloud, no data ever leaves the device. The privacy-preserving deployment surface for legal-sensitive workflows.

## Result

- **Three deployment surfaces** from one taxonomy: heuristic (CPU, no weights), deep-learning detector (Mac/Linux + GPU), Core ML classifier (iPhone / iPad / Mac, no network).
- **2,765 annotated images** from three public archives, normalised to a single COCO schema.
- **9,214 bounding-box annotations** across the 4 classes (`combined_coco.json`).
- **66 KB Core ML model** — small enough to embed in any iOS app.

## Engineering Highlights

- **Pragmatic model ladder.** Heuristic → CNN detector → on-device classifier — each model added because the previous one couldn't cover a specific operational need, not for novelty's sake.
- **Apple Silicon (MPS) acceleration.** Faster R-CNN inference uses `torch.device("mps")` when available, falling back to CPU. Real Mac-native performance without CUDA dependencies.
- **YOLO-format output.** YOLO is the lowest-common-denominator detection format — supported by every training framework, every annotation tool, every cloud vision API. Choosing it as the output makes the pipeline composable.
- **Single COCO source of truth.** `combined_coco.json` consolidates annotations across three different document archives (NIST, GSA, tobacco) — single schema, single annotation file, downstream tools don't need to know the provenance.
- **Production-friendly data discipline.** 766 MB of bulk images gitignored; 15 carefully-chosen sample images shipped so reviewers can clone and run end-to-end in under a minute without a 500 MB download.
- **On-device privacy story.** Core ML deployment means scanned legal docs never need to leave the user's machine — exactly the privacy posture document-intelligence buyers increasingly demand.

## Skills Demonstrated

Object detection (Faster R-CNN) · classical CV (OpenCV contours / Canny) · OCR pipeline (Tesseract) · Apple Silicon MPS acceleration · COCO ↔ YOLO format conversion · Apple Create ML / Core ML lifecycle · public-archive data curation (NIST + GSA + UCSF) · multi-pipeline ML system design · on-device privacy-preserving deployment.

## Why It Matters for MDEC

Document intelligence is one of the highest-growth ML application areas globally — every bank, insurer, legal firm, and government agency in Malaysia has a paper-PDF backlog. This project demonstrates the full lifecycle (data → multiple model architectures → Apple-native deployment) at production scale on a publicly verifiable dataset, with a clear privacy story that maps directly onto Malaysian regulators' expectations under PDPA 2010 and the recent 2024 amendments.

---

*Source code, trained Core ML model, sample images, and full pipeline documentation are all in this repository. The bulk training corpus (766 MB, 2,765 images) is gitignored — fetch from the public archives or work from the 15 representative samples that ship in `sample_images/`.*
