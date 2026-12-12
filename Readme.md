# Crime Abstractor — Privacy-Aware Violence Detection & Computer Vision Pipelines

A research and computer vision repository for **automated physical altercation/violence detection**, **privacy-preserving face pixelation**, **human & facial landmark verification**, and supporting **R&D prototypes** from the Crime Abstractor project.

---

## Repository Structure

```text
Paper works/
├── Core/                                  # Production-ready CV pipelines & outputs
│   ├── detect_fight_violence.py           # YOLOv8-Pose violence & involvement pipeline
│   ├── detect_human_face.py               # OpenCV YuNet + YOLOv8 human/face landmark pipeline
│   ├── README.md                          # Module-level notes for Core pipelines
│   ├── yolov8n-pose.pt                    # YOLOv8n Pose model weights (17 COCO keypoints)
│   ├── yolov8n.pt                         # YOLOv8n object detection weights
│   ├── face_detection_yunet_2023mar.onnx  # OpenCV YuNet face detection model
│   └── Saved_images/                      # Generated outputs, grids, CSV & JSON reports
│       ├── Fight/
│       │   ├── With face/                 # Annotated outputs with visible faces + 4x3 grid
│       │   ├── Blur face/                 # Annotated outputs with mosaic-blurred faces + 4x3 grid
│       │   ├── violence_detection_summary.csv
│       │   └── violence_detection_results.json
│       └── Sir and mam/                   # Annotated human/face outputs + 2x4 grid + CSV/JSON
│
├── External_Architecture/                 # Supporting R&D notebooks, apps & digital twin files
│   ├── README.md                          # R&D module notes
│   ├── *.ipynb                            # Weapon detection, crime visualization & model notebooks
│   ├── Critical_Chatbot.py                # Streamlit + Gemini critical helper assistant
│   ├── FaceRecoM.py / FaceRecoV.py        # OpenCV Haar-cascade frame & video capture scripts
│   ├── 01_District_wise_crimes.csv        # District-wise crime dataset for analytics
│   ├── dataset.yaml                       # YOLO dataset configuration
│   ├── Packet tracer.pkt                  # Network simulation topology
│   ├── AppCef/                            # Kivy mobile/desktop prototypes (Chatbot, SOSApp)
│   └── Digitaltwin/                       # Campus KML & spatial boundary assets
│
├── Photo/                                 # Sample evaluation image sets
│   ├── fight/                             # 12 fight/altercation test images
│   └── Sir and mam/                       # 8 portrait/subject verification images
│
├── .gitignore                             # Excludes >100 MB weights, binaries, datasets & temp files
└── Readme.md                              # Project documentation (this file)
```

> **Note:** Large binary builds (`.exe`, `.pkg`, `.pyz`), heavy model files (`.h5`, `.pb`, `.weights`), and raw training datasets (`dataset/`, `Gun/`, `MASK/`, `Sohas_weapon-Detection/`, `Weapontest and train/`) in `External_Architecture/` are excluded by `.gitignore` to keep the repository lightweight and within GitHub's 100 MB file limit.

---

## 1. Core Computer Vision Pipelines (`Core/`)

### 1.1 Fight & Violence Detection Pipeline (`Core/detect_fight_violence.py`)

A biomechanical posture and altercation analysis pipeline built on **Ultralytics YOLOv8 Pose (`yolov8n-pose.pt`)** using 17 COCO skeletal keypoints.

#### Key Features
- **Involvement Scoring (`calculate_involvement`)**: Estimates each detected person's physical involvement percentage based on arm extension/wrist elevation, inter-person proximity, and bounding-box overlap.
- **Skeletal Posture Overlay**: Renders clean black body skeleton lines (`BODY_SKELETON_CONNECTIONS`) while omitting head keypoints so facial anonymization remains unobstructed.
- **Dual Output Modes**:
  - `With face/` — Preserves original faces alongside bounding boxes, per-person involvement badges (`Person N: XX.X% Involved`), and a top HUD banner (`VIOLENCE DETECTED: XX.X% | PERSONS: N`).
  - `Blur face/` — Applies full-face pixel mosaic (`blur_full_face_mosaic`) from forehead to chin/jaw for surveillance privacy preservation.
- **Batch Reporting**: Generates 4x3 consolidated dataset montages (`image_set_grid.jpg`) for both modes plus `violence_detection_summary.csv` and `violence_detection_results.json`.

#### Usage
```powershell
cd Core
python detect_fight_violence.py --input "..\Photo\fight" --output ".\Saved_images\Fight"
```

| Flag | Short | Description |
|---|---|---|
| `--input` | `-i` | Directory containing input fight/altercation images |
| `--output` | `-o` | Base output directory for `With face/`, `Blur face/`, CSV, and JSON |

#### Fight Dataset Results (`Core/Saved_images/Fight/violence_detection_summary.csv`)

| Image Filename | Violence Conf. % | Persons | Person 1 Involvement | Person 2 Involvement |
|---|:---:|:---:|:---:|:---:|
| `1.webp` | 95.8% | 2 | 95.0% | 94.1% |
| `2.webp` | 98.0% | 2 | 96.3% | 97.3% |
| `3.webp` | 92.0% | 3 | 88.2% | 88.9% |
| `4.webp` | 95.4% | 2 | 93.5% | 95.0% |
| `5.webp` | 93.9% | 2 | 95.3% | 90.0% |
| `6.webp` | 96.4% | 2 | 96.3% | 94.0% |
| `New 1.jpeg` | 96.2% | 2 | 95.0% | 95.0% |
| `New 2.jpeg` | 98.8% | 2 | 97.0% | 98.2% |
| `New 3.jpeg` | 97.2% | 2 | 95.5% | 96.6% |
| `New 4.jpeg` | 97.5% | 2 | 96.1% | 96.5% |
| `WhatsApp Image 2026-10-30 at 10.58.51 AM.jpeg` | 94.2% | 2 | 93.6% | 92.5% |
| `WhatsApp Image 2026-10-30 at 10.58.52 A.jpeg` | 95.4% | 2 | 90.0% | 98.5% |

---

### 1.2 Human & Face Landmark Detection Pipeline (`Core/detect_human_face.py`)

A dual-model verification pipeline combining **OpenCV YuNet DNN** (`face_detection_yunet_2023mar.onnx`) and **Ultralytics YOLOv8** (`yolov8n.pt`) to verify human subjects, localize faces, and extract 5 facial keypoints.

#### Key Features
- **Dual Confidence Scoring**: Combines YOLOv8 person detection confidence with YuNet face detection confidence.
- **5-Point Facial Landmarks**: Plots right eye, left eye, nose tip, right mouth corner, and left mouth corner.
- **HUD & Collage**: Adds an analytics header (`HUMAN: XX.X% | FACE: XX.XX% | LANDMARKS: 5 PTS`) and builds a 2x4 `image_set_grid.jpg` alongside `detection_summary.csv` and `detection_results.json`.
- **Auto-Download Fallback**: Automatically fetches `face_detection_yunet_2023mar.onnx` from OpenCV Zoo if missing locally.

#### Usage
```powershell
cd Core
python detect_human_face.py --input "..\Photo\Sir and mam" --output ".\Saved_images\Sir and mam" --threshold 0.65
```

| Flag | Short | Default | Description |
|---|---|---|---|
| `--input` | `-i` | — | Input directory containing subject photos |
| `--output` | `-o` | — | Output directory for annotated images, grid, CSV, and JSON |
| `--threshold` | `-t` | `0.65` | YuNet face detection score threshold (`0.0`–`1.0`) |

#### Subject Verification Results (`Core/Saved_images/Sir and mam/detection_summary.csv`)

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

## 2. External Architecture & R&D (`External_Architecture/`)

This directory houses experimental notebooks, prototypes, and spatial simulation assets supporting the broader system architecture:

- **Weapon & Object Detection Notebooks**: `1.FinalModel.ipynb`, `1.FinalModel-MITHUN.ipynb`, `Accurate model.ipynb`, `Complete model.ipynb`, `Weapen objectdetection.ipynb`, `Crimevisualisation.ipynb`, and `CriticalHelper.ipynb`.
- **Webcam Face Capture Prototypes**: `FaceRecoM.py` (saves detected face frames periodically) and `FaceRecoV.py` (records annotated video streams using OpenCV Haar cascades).
- **Critical Helper AI (`Critical_Chatbot.py`)**: Streamlit interface integrating Gemini, Wikipedia summaries, OpenWeatherMap, and fact lookup tools.
- **Mobile/Desktop App Prototypes (`AppCef/`)**: Kivy UI modules (`Chatbot.py`, `SOS.py`, `SOSApp.py`, `main.py`, `buildozer.spec`).
- **Digital Twin & Networking**: Campus geospatial layers (`Digitaltwin/SECE clg.kml`) and network topology (`Packet tracer.pkt`).

---

## 3. Setup & Requirements

### Core Vision Pipelines
Install Python 3.9+ and the required computer vision dependencies:

```bash
pip install ultralytics opencv-python numpy
```

### Optional Dependencies (for `External_Architecture/`)
Depending on which prototype or notebook you run:

```bash
pip install jupyter streamlit google-generativeai requests wikipedia kivy joblib twilio
```

---

## 4. Security & Privacy Notes

- **API Keys**: Before deploying or sharing `External_Architecture/Critical_Chatbot.py` or `External_Architecture/AppCef/App/SOSApp.py`, move any embedded API keys/credentials into environment variables or a `.env` file (already ignored by `.gitignore`).
- **Dataset & Model Weights**: Heavy local weights (`.h5`, `.pb`, `.weights`) and training datasets are ignored via `.gitignore`.
