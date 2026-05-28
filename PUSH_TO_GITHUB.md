# Push This Repo to github.com/drnt2584

Step-by-step for getting `marketing-research-autoclassifier` onto your GitHub account.

> **Critical:** This folder has ~766 MB of bulk training images at `text-extractor/images/`. They're listed in `.gitignore` so they will **not** be uploaded. Verify with the safety check in step 2.

---

## 0. Folder rename (recommended)

The local folder is `PORTFOLIO`, which is too generic. Rename it first:

```bash
mv "/Users/drnt/AI/PORTFOLIO" "/Users/drnt/AI/marketing-research-autoclassifier"
cd "/Users/drnt/AI/marketing-research-autoclassifier"
```

(If you skip this, the rest still works — just keep using the old path.)

---

## 1. Create the empty repo on GitHub

1. Go to https://github.com/new (sign in as `drnt2584`).
2. Repository name: `marketing-research-autoclassifier`
3. **Public**.
4. Don't tick README / .gitignore / license — you already have them.
5. Click **Create repository**.

---

## 2. Initialise locally

```bash
cd "/Users/drnt/AI/marketing-research-autoclassifier"
git init -b main
git add .

# CRITICAL — verify no bulk data is staged
git status | grep -E "text-extractor/(images|processed_images|yolo_labels|newtest)/|\.mlproj/"
# ↑ this MUST print NOTHING. If anything appears, .gitignore isn't catching it.

# Size sanity check — total staged size should be well under 50 MB
git ls-files | xargs du -sh 2>/dev/null | sort -hr | head -10
# combined_coco.json (~4 MB) and sample_images/ (~5 MB) should be the biggest entries.

git commit -m "Initial commit: document region detector + on-device classifier"
```

---

## 3. Wire up the remote and push

```bash
git remote add origin https://github.com/drnt2584/marketing-research-autoclassifier.git
git push -u origin main
```

When it asks:
- **Username:** `drnt2584`
- **Password:** paste your `ghp_...` PAT

Repo will be live at **https://github.com/drnt2584/marketing-research-autoclassifier**.

---

## 4. Polish the repo page

On the GitHub repo page:

1. Click ⚙️ next to **About** in the right sidebar:
   - **Description:** `Document region detector — signatures, initials, redactions, dates. Faster R-CNN (MPS) + Apple Create ML on-device classifier.`
   - **Topics:** `computer-vision` · `object-detection` · `faster-rcnn` · `coreml` · `create-ml` · `document-intelligence` · `opencv` · `tesseract` · `pytorch` · `apple-silicon`
2. Confirm README renders with banner + architecture + annotation preview.
3. Pin to your profile.

---

## 5. The full portfolio link set for the MDEC officer

> **Profile:** https://github.com/drnt2584
>
> **Projects:**
> 1. https://github.com/drnt2584/ImgClass_Gender — cross-platform gender image classifier (SwiftUI + PyTorch/ONNX)
> 2. https://github.com/drnt2584/advanced_segment_clustering — casino customer analytics (HDBSCAN + migration scoring + Streamlit)
> 3. https://github.com/drnt2584/email-intent-classifier — 13-intent email classifier (5 model architectures)
> 4. https://github.com/drnt2584/rnn-stock-forecaster — RNN time-series forecaster
> 5. https://github.com/drnt2584/marketing-research-autoclassifier — document region detector + Core ML classifier

Five repos, five different problem types, three deployment targets (web/Streamlit, SwiftUI/macOS, on-device Core ML). Clean cross-domain ML portfolio.

---

## Common snags

| Problem | Fix |
|---|---|
| Push hangs / times out | `text-extractor/images/` was not caught. Stop with `Ctrl-C`, then: `git rm --cached -r text-extractor/images/ text-extractor/processed_images/ text-extractor/yolo_labels/ text-extractor/newtest/` and re-commit. |
| `combined_coco.json` rejected (too big) | It's 3.8 MB — should be fine. GitHub blocks files over 100 MB. If complaints arise, install Git LFS. |
| Want to also publish the bulk images | Use [Git LFS](https://git-lfs.com) or push them to a separate Hugging Face Datasets repo and link from the README. |
| Empty `text-extractor/sig.py/` folder shows up | It's gitignored. If it still leaks, manually `git rm -r --cached text-extractor/sig.py/` once. |
