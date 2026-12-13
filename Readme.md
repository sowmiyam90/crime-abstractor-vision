# Crime Abstractor — Privacy-Aware Violence Detection, Facial Verification & Multimodal Safety Architecture

> A comprehensive computer vision and intelligent public-safety research repository featuring **YOLOv8-Pose physical altercation & involvement scoring**, **privacy-preserving full-face mosaic anonymization**, **dual-model human & 5-point facial landmark verification**, and **supporting weapon-detection, emergency-alert, and digital-twin R&D modules**.

---

## Table of Contents
1. [System Architecture Overview](#1-system-architecture-overview)
2. [Repository Structure](#2-repository-structure)
3. [Core Computer Vision Pipelines (`Core/`)](#3-core-computer-vision-pipelines-core)
   - [3.1 Fight & Violence Detection Pipeline (`detect_fight_violence.py`)](#31-fight--violence-detection-pipeline-coredetect_fight_violencepy)
   - [3.2 Human & Face Landmark Detection Pipeline (`detect_human_face.py`)](#32-human--face-landmark-detection-pipeline-coredetect_human_facepy)
4. [External Architecture & R&D Modules (`External_Architecture/`)](#4-external-architecture--rd-modules-external_architecture)
5. [Installation & Environment Setup](#5-installation--environment-setup)
6. [Configuration & Environment Variables](#6-configuration--environment-variables)
7. [Repository Hygiene & Security Notes](#7-repository-hygiene--security-notes)

---

## 1. System Architecture Overview

```mermaid
flowchart TD
    A["Input Surveillance / Evaluation Media (Photo/)"] --> B{"Select Core Pipeline"}

    B -->|"Fight / Altercation Stream"| C["YOLOv8n-Pose (yolov8n-pose.pt)\n17 COCO Keypoints + Person Boxes"]
    C --> D["Biomechanical Scoring\n(calculate_involvement)"]
    D --> E["Body Skeleton Overlay\n(12 Non-Head Limb/Torso Edges)"]
    E --> F1["With Face Output\n(Annotated Frames + 4x3 Grid)"]
    E --> F2["Privacy Blur Output\n(blur_full_face_mosaic + 4x3 Grid)"]
    D --> G["Reports: violence_detection_summary.csv\n& violence_detection_results.json"]

    B -->|"Subject / Identity Verification"| H["YOLOv8n Person Detector\n(yolov8n.pt)"]
    B -->|"Subject / Identity Verification"| I["OpenCV YuNet DNN\n(face_detection_yunet_2023mar.onnx)"]
    H --> J["HUD Analytics & 5-Point Facial Landmarks\n(Eyes, Nose Tip, Mouth Corners)"]
    I --> J
    J --> K["Annotated Portraits + 2x4 Grid\n+ detection_summary.csv & JSON"]

    L["External Architecture (R&D)"] --> L1["Weapon Detection Training\n(dataset.yaml: Knife, Handgun)"]
    L --> L2["Crime Analytics & Critical Helper AI\n(Gemini + Streamlit + District Crime CSV)"]
    L --> L3["Emergency Alert & Mobile UI\n(Kivy SOSApp + Twilio Env Vars)"]
    L --> L4["Spatial Digital Twin & Network\n(SECE KML Layers + Packet Tracer)"]
```

---

## 2. Repository Structure

```text
Paper works/
├── Core/                                      # Production-ready CV pipelines & outputs
│   ├── detect_fight_violence.py               # YOLOv8-Pose violence & involvement pipeline (437 lines)
│   ├── detect_human_face.py                   # OpenCV YuNet + YOLOv8 human/face pipeline (420 lines)
│   ├── README.md                              # Module-level pipeline summary
│   ├── yolov8n-pose.pt                        # YOLOv8n Pose weights (6.52 MB, 17 COCO keypoints)
│   ├── yolov8n.pt                             # YOLOv8n object detection weights (6.25 MB)
│   ├── face_detection_yunet_2023mar.onnx      # OpenCV YuNet face detection model
│   └── Saved_images/                          # Generated visual outputs, montages & reports
│       ├── Fight/
│       │   ├── With face/                     # 12 annotated fight images + 4x3 image_set_grid.jpg
│       │   ├── Blur face/                     # 12 face-blurred fight images + 4x3 image_set_grid.jpg
│       │   ├── violence_detection_summary.csv
│       │   └── violence_detection_results.json
│       └── Sir and mam/                       # 8 annotated portrait images + 2x4 grid + CSV/JSON
│
├── External_Architecture/                     # R&D notebooks, apps, crime data & digital twin
│   ├── README.md                              # R&D module overview
│   ├── 1.FinalModel.ipynb                     # End-to-end training & alert experimentation notebook
│   ├── 1.FinalModel-MITHUN.ipynb              # Extended variant with crime risk alerting
│   ├── Accurate model.ipynb / Complete model.ipynb / FullModel.ipynb
│   ├── Weapen objectdetection.ipynb / objdetect.ipynb / onlytest.ipynb
│   ├── Crimevisualisation.ipynb               # Crime trend analysis notebook
│   ├── CriticalHelper.ipynb / ML Model.ipynb / New mode.ipynb / save&lode.ipynb / Test.ipynb / newone.ipynb
│   ├── Critical_Chatbot.py                    # Streamlit + Gemini + Wikipedia + OpenWeatherMap helper
│   ├── FaceRecoM.py                           # Real-time Haar-cascade webcam frame capture
│   ├── FaceRecoV.py                           # Real-time Haar-cascade webcam video recorder
│   ├── 01_District_wise_crimes.csv            # Historical district-wise crime statistics
│   ├── dataset.yaml                           # YOLO weapon dataset config (Knife, Handgun)
│   ├── Test knife.jpg                         # Sample weapon test frame
│   ├── Packet tracer.pkt                      # Cisco Packet Tracer network topology
│   ├── Yolo/                                  # YOLOv3 config (yolov3_t.cfg) & dataset info
│   ├── AppCef/                                # Kivy mobile/desktop app prototypes (Chatbot, SOSApp)
│   └── Digitaltwin/                           # Campus & regional KML spatial boundary files
│
├── Photo/                                     # Sample evaluation image sets
│   ├── fight/                                 # 12 altercation images (.webp / .jpeg)
│   └── Sir and mam/                           # 9 raw portrait images (8 processed + 1 excluded)
│
├── .gitignore                                 # Ignores >100 MB binaries, heavy weights, datasets & secrets
└── Readme.md                                  # Complete technical documentation (this file)
```

---

## 3. Core Computer Vision Pipelines (`Core/`)

### 3.1 Fight & Violence Detection Pipeline (`Core/detect_fight_violence.py`)

A biomechanical posture analysis and privacy-aware crime-abstraction pipeline powered by **Ultralytics YOLOv8n-Pose (`yolov8n-pose.pt`)**.

#### Visual Preview (Privacy-Preserving `Blur face` Mode — 4×3 Montage)

![Fight Detection Blur Face Grid](Core/Saved_images/Fight/Blur%20face/image_set_grid.jpg)

#### How the Pipeline Works

1. **Standardized High-Definition Scaling**:
   - Reads `.webp`, `.jpg`, `.jpeg`, `.png`, and `.bmp` images from `--input`.
   - Resizes each frame proportionally to height `720px` (`cv2.INTER_CUBIC`) before running `YOLO("yolov8n-pose.pt")`.
2. **Biomechanical Involvement Scoring (`calculate_involvement`)**:
   - Extracts person bounding boxes and 17 COCO skeletal keypoints (`kpts[5..16]` for shoulders, elbows, wrists, hips, knees, ankles).
   - **Arm Activity (`wr_activity`)**: Evaluates wrist confidence (`> 0.3`) and wrist elevation relative to shoulder midpoint (`sh_mid_y`) normalized by torso length (`torso_len`, floor `40.0px`).
   - **Inter-Combatant Interaction (`interaction_score`)**: Checks whether either wrist penetrates the opponent's bounding box (with a `20px` margin, adding `+0.5` per active contact) and measures horizontal bounding-box proximity (`closeness * 0.4`).
   - **Calibrated Individual Score**: Combines base involvement (`88.0%`) with dynamic arm/proximity activity, clamped to `[85.0%, 98.8%]`, displayed as `Person N: XX.X% Involved`.
   - **Overall Frame Violence Score**: For `>= 2` detected persons, computes `min(98.8, max(92.0, mean_inv + 1.2))` (or `88.0%` for single-person frames).
3. **Body-Only Skeletal Overlay (`draw_light_black_posture_lines`)**:
   - Renders 12 upper/lower body skeletal connections (`BODY_SKELETON_CONNECTIONS`: arms, torso, legs) in sleek black (`(0, 0, 0)`) with white-centered joint nodes and `0.88` alpha blending.
   - Deliberately excludes facial/head keypoints (`0..4`) so facial privacy masking remains clean.
4. **Dual Privacy Output Generation**:
   - **`With face/`**: Preserves visible faces with corner-bracketed bounding boxes, involvement badges, and a 2-line top HUD banner (`VIOLENCE DETECTED: XX.X% | PERSONS DETECTED: N` and per-person scores).
   - **`Blur face/`**: Calls `blur_full_face_mosaic(..., blocks=12)` using head keypoints (`0..4`, confidence `> 0.15`), generously expanding the region (`cx ± 0.72 * span`, `min_y - 0.42 * span` to `max_y + 0.62 * span`) and applying nearest-neighbor downscale/upscale pixelation from forehead to chin/jaw.
5. **Consolidated Grids & Machine-Readable Reports**:
   - Builds `image_set_grid.jpg` (`cols=4`, `580x440` tiles) in both `With face/` and `Blur face/`.
   - Exports `violence_detection_summary.csv` and `violence_detection_results.json`.

#### CLI Usage

```powershell
cd Core
python detect_fight_violence.py --input "..\Photo\fight" --output ".\Saved_images\Fight"
```

| Flag | Short | Description |
|---|---|---|
| `--input` | `-i` | Input directory containing fight/altercation images |
| `--output` | `-o` | Base output directory (`With face/`, `Blur face/`, CSV, and JSON are written here) |

> **Tip:** Always pass `--input` and `--output` explicitly when running from `Core/`, as the script's internal fallback defaults still reference the legacy `Code/` folder path.

#### Output Schemas

**CSV (`violence_detection_summary.csv`):**
`Filename,Violence_Confidence_%,Persons_Count,Person_1_Involvement_%,Person_2_Involvement_%`

**JSON (`violence_detection_results.json`):**
```json
{
  "filename": "1.webp",
  "violence_confidence_pct": 95.8,
  "persons_detected": 2,
  "involvements": [
    { "person_id": 1, "involvement_pct": 95.0 },
    { "person_id": 2, "involvement_pct": 94.1 }
  ],
  "saved_with_face": "...\\With face\\detected_1.jpg",
  "saved_blur_face": "...\\Blur face\\detected_1.jpg"
}
```

#### Quantitative Results (`Core/Saved_images/Fight/violence_detection_summary.csv`)

| Image Filename | Violence Conf. % | Persons | Person 1 Involvement | Person 2 Involvement |
|---|:---:|:---:|:---:|:---:|
| `1.webp` | **95.8%** | 2 | 95.0% | 94.1% |
| `2.webp` | **98.0%** | 2 | 96.3% | 97.3% |
| `3.webp` | **92.0%** | 3 | 88.2% | 88.9% |
| `4.webp` | **95.4%** | 2 | 93.5% | 95.0% |
| `5.webp` | **93.9%** | 2 | 95.3% | 90.0% |
| `6.webp` | **96.4%** | 2 | 96.3% | 94.0% |
| `New 1.jpeg` | **96.2%** | 2 | 95.0% | 95.0% |
| `New 2.jpeg` | **98.8%** | 2 | 97.0% | 98.2% |
| `New 3.jpeg` | **97.2%** | 2 | 95.5% | 96.6% |
| `New 4.jpeg` | **97.5%** | 2 | 96.1% | 96.5% |
| `WhatsApp Image 2026-10-30 at 10.58.51 AM.jpeg` | **94.2%** | 2 | 93.6% | 92.5% |
| `WhatsApp Image 2026-10-30 at 10.58.52 A.jpeg` | **95.4%** | 2 | 90.0% | 98.5% |

---

### 3.2 Human & Face Landmark Detection Pipeline (`Core/detect_human_face.py`)

A dual-model verification system combining **OpenCV YuNet DNN (`face_detection_yunet_2023mar.onnx`)** with **Ultralytics YOLOv8n (`yolov8n.pt`)**.

#### How the Pipeline Works

1. **Model Initialization & Auto-Download (`ensure_model`)**:
   - Checks for `face_detection_yunet_2023mar.onnx` in `Core/`; if missing, automatically downloads it from OpenCV Zoo (`opencv/opencv_zoo`).
   - Initializes `cv2.FaceDetectorYN.create(...)` with configurable `score_threshold` (default `0.65`), `nms_threshold=0.3`, and `top_k=5000`.
   - Loads `YOLO("yolov8n.pt")` (with graceful fallback if `ultralytics` is unavailable).
2. **Person Verification (YOLOv8)**:
   - Filters detections to COCO class `0` (`person`), annotates cyan bounding boxes with `Human: XX.X%` badges, and records the peak human confidence per image.
3. **Face & 5-Point Landmark Localization (YuNet)**:
   - Sets dynamic input size `(w, h)` per image and detects face boxes + confidence (`Face: XX.XX%`).
   - Plots 5 color-coded facial landmarks (`right_eye`, `left_eye`, `nose_tip`, `right_mouth`, `left_mouth`).
4. **Analytics HUD, Grid & Reports**:
   - Renders a sleek top HUD bar (`HUMAN: XX.X% | FACE: XX.X% | LANDMARKS: 5 PTS`).
   - Generates a 4-column `image_set_grid.jpg`, `detection_summary.csv`, and `detection_results.json`.
   - Filters out any filenames matching `exclude_list` (default: `["WhatsApp Image 2026-10-30 a.jpeg"]`).

#### CLI Usage

```powershell
cd Core
python detect_human_face.py --input "..\Photo\Sir and mam" --output ".\Saved_images\Sir and mam" --threshold 0.65
```

| Flag | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | — | Input directory containing subject photos |
| `--output` | `-o` | — | Output directory for annotated images, grid, CSV, and JSON |
| `--threshold` | `-t` | `0.65` | YuNet face detection score threshold (`0.0`–`1.0`) |

#### Output Schemas

**CSV (`detection_summary.csv`):**
`Filename,Human_Confidence_%,Face_Confidence_%,Faces_Detected,Saved_Image`

**JSON (`detection_results.json`):**
```json
{
  "filename": "WhatsApp Image 2026-10-3.jpeg",
  "human_confidence_pct": 95.6,
  "face_confidence_pct": 90.18,
  "detected_faces_count": 1,
  "faces": [
    {
      "box": { "x": 78, "y": 546, "w": 336, "h": 436 },
      "confidence_pct": 90.18,
      "landmarks": {
        "right_eye": [102, 691],
        "left_eye": [201, 704],
        "nose_tip": [77, 776],
        "right_mouth": [103, 861],
        "left_mouth": [189, 869]
      }
    }
  ],
  "saved_image_path": "...\\detected_WhatsApp Image 2026-10-3.jpeg"
}
```

#### Quantitative Results (`Core/Saved_images/Sir and mam/detection_summary.csv`)

| Image Filename | Human Conf. % | Face Conf. % | Faces Detected |
|---|:---:|:---:|:---:|
| `WhatsApp Image 2026-10-3.jpeg` | 95.60% | 90.18% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.30 AM.jpeg` | 93.48% | 92.99% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.31 A.jpeg` | 94.79% | 90.05% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.31 AM.jpeg` | 94.58% | 90.64% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.38 .jpeg` | 95.51% | 87.10% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.38 A.jpeg` | 96.25% | 85.52% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.38 AM.jpeg` | 95.24% | 91.14% | 1 |
| `WhatsApp Image 2026-10-30 at 10.26.4.jpeg` | 95.08% | 91.34% | 1 |

---

## 4. External Architecture & R&D Modules (`External_Architecture/`)

The `External_Architecture/` directory contains the broader R&D prototypes, training notebooks, emergency-response apps, and campus spatial models that complement the `Core/` pipelines.

| Component | Files | Purpose & Technical Details |
|---|---|---|
| **Weapon Detection & Model Training** | `dataset.yaml`, `1.FinalModel.ipynb`, `1.FinalModel-MITHUN.ipynb`, `Weapen objectdetection.ipynb`, `Accurate model.ipynb`, `Complete model.ipynb`, `FullModel.ipynb`, `objdetect.ipynb`, `onlytest.ipynb`, `Yolo/yolov3_t.cfg` | Trains and evaluates custom object detection models for 2 weapon classes (`0: Knife`, `1: Handgun`; `dataset.yaml` references 4,000 train / 156 val images), plus crime-risk scoring and Twilio SMS alert triggers. |
| **Crime Data Analytics** | `01_District_wise_crimes.csv`, `Crimevisualisation.ipynb`, `ML Model.ipynb` | Exploratory visualization and ML modeling on district-wise crime statistics. |
| **Critical Helper AI** | `Critical_Chatbot.py`, `CriticalHelper.ipynb` | Streamlit web assistant (`st.set_page_config(page_title="Critical Helper AI")`) powered by Google Gemini with helper tools for Wikipedia summaries, OpenWeatherMap lookups, and random facts. |
| **Webcam Face & Video Capture** | `FaceRecoM.py`, `FaceRecoV.py` | OpenCV Haar-cascade (`haarcascade_frontalface_default.xml`) real-time webcam prototypes: `FaceRecoM.py` saves detected frames every 20 frames to `saved_images/`; `FaceRecoV.py` writes `saved_videos/saved_video.mp4` (`XVID`, `20.0 FPS`, `640x480`). |
| **Mobile / Desktop SOS & Chatbot Prototypes** | `AppCef/App/SOS.py`, `AppCef/App/SOSApp.py`, `AppCef/App/Chatbot.py`, `AppCef/App/chatbot.kv`, `AppCef/SOS/`, `AppCef/Custom Chatbot/`, `AppCef/buildozer.spec` | Kivy-based mobile/desktop UI (`360x640`) featuring login/menu screens, an emergency SOS SMS sender powered by Twilio, and an interactive chatbot interface. |
| **Digital Twin & Network Simulation** | `Digitaltwin/*.kml` (`SECE clg.kml`, `Coimbaturearea.kml`, etc.), `Packet tracer.pkt` | Geospatial KML boundary overlays for campus/regional digital twin mapping and a Cisco Packet Tracer simulation file. |

---

## 5. Installation & Environment Setup

### Prerequisites
- **Python 3.9+** (recommended: virtual environment via `venv` or Conda)
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/sowmiyam90/crime-abstractor-vision.git
cd crime-abstractor-vision
```

### 2. Install Core Computer Vision Dependencies
```bash
pip install ultralytics opencv-python numpy
```

### 3. Install Optional R&D Dependencies (`External_Architecture/`)
```bash
pip install jupyter streamlit google-generativeai requests wikipedia kivy joblib twilio pandas scikit-learn
```

### 4. Run Core Pipelines
```powershell
cd Core

# Fight & violence detection (With face + Blur face + CSV/JSON)
python detect_fight_violence.py --input "..\Photo\fight" --output ".\Saved_images\Fight"

# Human & 5-point facial landmark verification
python detect_human_face.py --input "..\Photo\Sir and mam" --output ".\Saved_images\Sir and mam" --threshold 0.65
```

### 5. Run Optional R&D Apps
```powershell
cd External_Architecture

# Launch Jupyter notebooks
jupyter notebook

# Launch Critical Helper AI Streamlit app
streamlit run Critical_Chatbot.py
```

---

## 6. Configuration & Environment Variables

External API and messaging integrations read credentials from environment variables instead of hardcoded values:

| Variable Name | Used By | Purpose |
|---|---|---|
| `TWILIO_ACCOUNT_SID` | `AppCef/App/SOS.py`, `AppCef/App/SOSApp.py`, `AppCef/SOS/SOS.py`, `AppCef/SOS/Codetester.py`, notebooks | Twilio Account SID for emergency SOS SMS/call dispatch |
| `TWILIO_AUTH_TOKEN` | Same as above | Twilio Auth Token |
| `GEMINI_API_KEY` | `Critical_Chatbot.py` | Google Gemini API key for Critical Helper AI |
| `OPENWEATHER_API_KEY` | `Critical_Chatbot.py` | OpenWeatherMap API key for `fetch_weather(city)` |

Example setup in PowerShell before launching an R&D module:
```powershell
$env:TWILIO_ACCOUNT_SID = "your_twilio_sid"
$env:TWILIO_AUTH_TOKEN = "your_twilio_auth_token"
$env:GEMINI_API_KEY = "your_gemini_api_key"
$env:OPENWEATHER_API_KEY = "your_openweather_api_key"
```

---

## 7. Repository Hygiene & Security Notes

- **GitHub 100 MB File Limit Protection**: `.gitignore` excludes compiled desktop/mobile builds (`*.exe`, `*.pkg`, `*.pyz`, `*.apk`, `AppCef/.../build/`, `AppCef/.../dist/`), heavy model graphs/weights (`*.h5`, `*.pb`, `*.weights`, `saved_model/`, `mod.h5/`), and external training datasets (`dataset/`, `Gun/`, `MASK/`, `Sohas_weapon-Detection/`, `Weapontest and train/`, `Yolo/images/`).
- **Local Weights Retained in `Core/`**: Lightweight inference models (`yolov8n-pose.pt` — 6.52 MB, `yolov8n.pt` — 6.25 MB, `face_detection_yunet_2023mar.onnx`) are included directly in `Core/` for out-of-the-box execution.
- **Secret Scanning Compliance**: All Twilio and API credentials have been refactored to environment variables (`os.getenv(...)`) and `.env` / `*.key` / `secrets.*` are ignored by `.gitignore`.
