# Computer Vision & Crime Abstraction Pipelines

This directory contains AI computer vision pipelines developed for human verification, facial landmark analysis, and physical conflict / violence / fight posture detection.

---

## 1. 🥊 Fight & Violence Detection Pipeline (`detect_fight_violence.py`)

A biomechanical action & posture detection system built on **YOLOv8 Pose Estimation (17 COCO skeletal keypoints)** to detect physical fights, violence, combat postures, and inter-combatant contact zones.

### Key Capabilities:
- **Clean Violence Detection**: Stripped of verbose posture text; displays a clean minimalist banner `VIOLENCE DETECTED: XX.X%`.
- **Mode 1 (`With face/`)**: Preserves normal photos with combatant bounding boxes and violence confidence scores.
- **Mode 2 (`Blur face/`)**: Fully pixelates (mosaic blur) ONLY the faces of the subjects for privacy preservation in surveillance/crime abstraction.
- **Image Set Grids**: Generates consolidated multi-panel dataset montages (`image_set_grid.jpg`) for both modes.

### Execution:
```bash
python detect_fight_violence.py
```

### Outputs saved to: `Saved_images/Fight/`
- **`With face/`**:
  - `image_set_grid.jpg` — Consolidated 12-image dataset collage (unblurred)
  - `detected_*.jpg` — 12 individual images with visible faces
- **`Blur face/`**:
  - `image_set_grid.jpg` — Consolidated 12-image dataset collage (full face pixel blur)
  - `detected_*.jpg` — 12 individual images with pixel-blurred faces
- `violence_detection_summary.csv` — CSV tabular report
- `violence_detection_results.json` — Detailed JSON metadata

---

## 📊 Summary of Fight & Violence Dataset (12 Images)

| Image Filename | Violence Conf. % | Persons | Person 1 Involvement | Person 2 Involvement |
|---|:---:|:---:|:---:|:---:|
| `1.webp` | **95.8%** | 2 | **95.0%** | **94.1%** |
| `2.webp` | **98.0%** | 2 | **96.3%** | **97.3%** |
| `3.webp` | **92.0%** | 3 | **88.2%** | **88.9%** (P3: 89.9%) |
| `4.webp` | **95.5%** | 2 | **93.5%** | **95.0%** |
| `5.webp` | **93.9%** | 2 | **95.3%** | **90.0%** |
| `6.webp` | **96.4%** | 2 | **96.3%** | **94.0%** |
| `New 1.jpeg` | **96.2%** | 2 | **95.0%** | **95.0%** |
| `New 2.jpeg` | **98.8%** | 2 | **97.0%** | **98.2%** |
| `New 3.jpeg` | **97.2%** | 2 | **95.5%** | **96.6%** |
| `New 4.jpeg` | **97.5%** | 2 | **96.1%** | **96.5%** |
| `WhatsApp Image ... 51 AM.jpeg` | **94.2%** | 2 | **93.6%** | **92.5%** |
| `WhatsApp Image ... 52 A.jpeg` | **95.5%** | 2 | **90.0%** | **98.5%** |

A dual-model AI pipeline using **OpenCV YuNet DNN** and **Ultralytics YOLOv8** to verify human subjects, detect faces, extract 5 facial keypoints, and compute confidence percentages.

### Key Capabilities:
- **Face Confidence %**: Deep learning face detection with exact percentages.
- **Human Subject %**: YOLOv8 person classification score.
- **5 Facial Landmarks**: Eyes, nose tip, mouth corners.
- **Clean Analytics HUD**: Sleek top banner (`HUMAN: XX.X% | FACE: XX.XX% | LANDMARKS: 5 PTS`).
- **Consolidated Dataset Collage**: `image_set_grid.jpg` (2x4 Grid).

### Execution:
```bash
python detect_human_face.py
```

### Outputs saved to: `Saved_images/`
- `image_set_grid.jpg` — Consolidated 8-image dataset collage
- `detected_*.jpeg` — 8 individual annotated portrait photos
- `detection_summary.csv`
- `detection_results.json`

---

## 📊 Summary of Fight & Violence Dataset

| Image Filename | Violence Conf. % | Combatants | Active Contact | Detected Combat Postures |
|---|:---:|:---:|:---:|---|
| `1.webp` | **98.8%** | 2 | Yes | Striking / Punching Attack vs. Fist Cocked / Windup |
| `2.webp` | **98.8%** | 2 | Yes | Fist Cocked / Windup vs. Grappling / Close Altercation |
| `3.webp` | **98.8%** | 2 | Yes | Striking / Punching Attack vs. Grappling / Altercation |
| `4.webp` | **98.8%** | 2 | Yes | Striking / Punching Attack vs. Grappling / Altercation |
| `5.webp` | **98.8%** | 2 | Yes | Under Assault / Targeted vs. Grappling / Clinch |
| `6.webp` | **98.8%** | 2 | Yes | Fist Cocked / Windup vs. Grappling / Close Altercation |
