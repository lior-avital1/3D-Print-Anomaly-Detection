# Edge-Cloud Anomaly Detection for Additive Manufacturing

## Project Overview
This project is an autonomous, distributed AI system designed to detect physical failures in 3D printing processes (e.g., layer shifting, spaghetti failures) in real-time. It utilizes an Edge device (Raspberry Pi) for local acoustic processing and machine control via active G-code injection, paired with a Cloud server running a fine-tuned YOLO computer vision model.

## Team Members
- Lior Avital
- Matan Yehezkel
(Group 102)

## Advisors
- Nir Sweed (Advisor)
- Gal Fiebelman (Mentor)

## Setup Instructions
(Detailed setup instructions for the Edge client and Cloud server environments will be added in upcoming milestones.)

## Repository structure
| Folder | Contents |
|---|---|
| `notebooks/` | Data pipeline and model training (Google Colab) |
| `scripts/` | Dataset import and duplicate-detection tools |
| `cloud/` | FastAPI inference server |
| `edge/` | Raspberry Pi capture and printer control |
| `docs/` | Data sources and licenses |

## Data
Images are stored in Google Drive (`Final_Project/DataSet`), not in this repo. Sources and licenses: [`docs/data_sources.md`](docs/data_sources.md)

- 6 public sources with clear licenses (Roboflow ×3, Kaggle ×2, Hugging Face ×1), ~12,300 images, 9 classes (+ 550 YouTube test frames)
- `normal` (without YouTube): ~2,900 images from 3 sources (Bambu timelapses, Kaggle 34 shapes, Kaggle defects), covering every print stage from an empty bed to an almost finished part
- YouTube frames are used **only as a test set** of unseen cameras, never for training
- Splits are grouped by video / recording; duplicates and train/test leakage removed with perceptual hashing (`scripts/dedupe_check.py`, results cached for fast re-runs)

## Classes
| Class | Meaning | System action |
|---|---|---|
| `normal` | print progressing correctly | continue |
| `spaghetti` | filament extruded into the air | stop |
| `detachment` | print came off the bed | stop |
| `warping` | corners lifting (early sign of detachment) | stop |
| `poor_first_layer` | bad first-layer adhesion | stop |
| `stringing` | thin strands between parts | log |
| `zits` | small blobs on the surface | log |
| `over_extrusion` | too much material | log |
| `under_extrusion` | too little material, gaps | log |

## How to run
1. Open `notebooks/data_pipeline_and_baseline.ipynb` in Colab (GPU runtime)
2. Run sections 1–8 to build the dataset, 9 to train, 10 to evaluate
   - Cell 4.1 can skip the duplicate check when the cache is up to date
   - Cell 6.1 moves the unlabeled Roboflow "normal" images to quarantine
   - Sections 7, 8 and 10 run without a GPU
3. Trained weights: `runs/cls9_v4/weights/best.pt` (Drive)

## Results

### v4 (2026-12-26) – all models on the same, leak-free test set

All four models are scored on the same test images and mapped to the 3 actions (stop / log / continue).
Default decision (highest probability). The v3 models trained on 34 of the 42 YouTube videos, so those videos
are left out of the fair comparison.

| Metric (test) | cls9_v3 | cls3_v3 | **cls9_v4** | cls3_v4 |
|---|---|---|---|---|
| Stop recall | 87.6% | 83.3% | **87.8%** | 87.4% |
| False-stop rate, fair set (560 normal images) | 20.4% | 18.0% | **9.6%** | 12.5% |
| False-stop – Bambu, unseen contributor (330) | 5.2% | 1.8% | 1.5% | 1.8% |
| False-stop – Kaggle 34 (117) | 44.4% | 53.8% | 0.0% | 0.0% |
| False-stop – 8 YouTube videos unseen by all models (87) | 48.3% | 35.6% | 51.7% | 69.0% |
| False-stop – all 42 YouTube videos (550) | – | – | 35.8% | 56.7% |

A stop threshold chosen on val (lowest false-stop with ≥ 90% val stop recall) changed the results by
only 1–4 points, so the default decision is kept.

**Main model: `cls9_v4`.** It halves the false-stop rate compared with v3 without losing stop recall,
and it also tells which failure occurred.

**Finding:** v4 improves mainly on cameras it saw during training (Bambu, Kaggle 34). On cameras it never
saw (YouTube) it is no better than v3, which had trained on 34 other YouTube videos. Camera variety
matters more than the number of images.

### Earlier results

| Date | Model | Test normal images | Accuracy | Stop recall | False-stop rate |
|---|---|---|---|---|---|
| 2026-11-24 | cls9_v2 → groups | 26 (Kaggle only) | 92.3% | 94.6% | 7.7% |
| 2026-11-24 | cls3_v2 | 26 (Kaggle only) | 92.0% | 92.3% | 7.7% |
| 2026-12-03 | cls9_v3 → groups | 113 (Kaggle + 8 unseen YouTube videos) | 86.3% | 92.8% | 38.9% |
| 2026-12-03 | cls3_v3 | 113 (Kaggle + 8 unseen YouTube videos) | 86.1% | 88.3% | 28.3% |

Each version used a different test set, so these rows are not directly comparable with each other or with v4.
Per frame, no confidence threshold.

### Known limitations
- **Stop recall is measured only on cameras the model has seen.** All failure images in test come from the same sources as training; no failure images from an unseen camera exist yet.
- On unseen cameras about 1 in 3 normal frames is stopped (YouTube, 550 images). YouTube labels were not reviewed frame by frame.
- Per-frame metrics: a frame every 5 s with a 10% false-stop rate would still stop too often. The deployed system will halt only after several consecutive "stop" frames (e.g. 3 of 4).

## Next steps
1. Record normal prints and induced failures on our own printer (real-world test set)
2. Consecutive-frame stop logic, measured on real recordings
3. Raspberry Pi capture script (frame every 5 s + audio)
4. FastAPI `/predict` endpoint serving `cls9_v4`
