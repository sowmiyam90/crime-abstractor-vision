"""
Human Face & Person Detection Pipeline
======================================
This script scans photos, detects human presence and faces,
calculates confidence percentages for both human classification and facial recognition,
plots key facial landmarks (eyes, nose, mouth), and saves annotated results.

- Model 1 (Face): OpenCV YuNet DNN Face Detector (detects faces + 5 landmarks + confidence)
- Model 2 (Person): Ultralytics YOLOv8 (detects human person + confidence)
"""

import os
import sys
import glob
import json
import csv
import argparse
import urllib.request
import cv2
import numpy as np

# Optional YOLO import with graceful fallback
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False


YUNET_MODEL_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


def ensure_model(model_path: str):
    """Ensure the YuNet ONNX face detection model is available locally."""
    if not os.path.exists(model_path):
        print(f"[*] Downloading YuNet Face Detection model from OpenCV Zoo...")
        try:
            urllib.request.urlretrieve(YUNET_MODEL_URL, model_path)
            print(f"[+] Download complete: {model_path}")
        except Exception as e:
            print(f"[-] Failed to download YuNet model: {e}")
            raise


def draw_corner_brackets(img, pt1, pt2, color=(0, 255, 127), thickness=2, length=18):
    """Draw stylish high-tech corner brackets around bounding box."""
    x1, y1 = pt1
    x2, y2 = pt2
    
    # Top-Left
    cv2.line(img, (x1, y1), (x1 + length, y1), color, thickness)
    cv2.line(img, (x1, y1), (x1, y1 + length), color, thickness)
    # Top-Right
    cv2.line(img, (x2, y1), (x2 - length, y1), color, thickness)
    cv2.line(img, (x2, y1), (x2, y1 + length), color, thickness)
    # Bottom-Left
    cv2.line(img, (x1, y2), (x1 + length, y2), color, thickness)
    cv2.line(img, (x1, y2), (x1, y2 - length), color, thickness)
    # Bottom-Right
    cv2.line(img, (x2, y2), (x2 - length, y2), color, thickness)
    cv2.line(img, (x2, y2), (x2, y2 - length), color, thickness)


def draw_label_badge(img, text, origin, bg_color=(20, 20, 20), text_color=(255, 255, 255), scale=0.55, thickness=1):
    """Draw a modern rounded badge with text above bounding box."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    pad_x, pad_y = 8, 6

    # Ensure coordinates stay within frame
    y_top = max(0, y - h - pad_y * 2)
    y_bot = y_top + h + pad_y * 2
    x_right = min(img.shape[1], x + w + pad_x * 2)

    # Semi-transparent badge background
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y_top), (x_right, y_bot), bg_color, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    
    # Border
    cv2.rectangle(img, (x, y_top), (x_right, y_bot), (120, 120, 120), 1)
    
    # Text
    cv2.putText(img, text, (x + pad_x, y_top + h + pad_y - 2), font, scale, text_color, thickness, cv2.LINE_AA)


def draw_hud_header(img, human_conf, face_conf, landmarks_count):
    """Draw a sleek analytics HUD banner at the top of the image showing confidence & landmarks only."""
    h, w, _ = img.shape
    banner_height = 46
    overlay = img.copy()
    
    # Top bar dark background
    cv2.rectangle(overlay, (0, 0), (w, banner_height), (15, 17, 23), -1)
    cv2.addWeighted(overlay, 0.88, img, 0.12, 0, img)
    
    # Bottom accent line for banner
    cv2.line(img, (0, banner_height), (w, banner_height), (0, 200, 255), 2)
    
    # Status badges (stats only, without title)
    human_str = f"HUMAN: {human_conf:.1f}%" if human_conf is not None else "HUMAN: N/A"
    face_str = f"FACE: {face_conf:.1f}%" if face_conf is not None else "FACE: NONE"
    pts_str = f"LANDMARKS: {landmarks_count} PTS"
    
    status_text = f"{human_str}  |  {face_str}  |  {pts_str}"
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, status_text, (16, 30), font, 0.58, (240, 240, 240), 1, cv2.LINE_AA)


def create_image_set_grid(image_paths, output_path, cols=4, thumb_height=750):
    """Combine individual annotated images into a professional image set grid/montage."""
    if not image_paths:
        return
        
    thumbs = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        thumb_w = int(w * (thumb_height / h))
        resized = cv2.resize(img, (thumb_w, thumb_height), interpolation=cv2.INTER_AREA)
        
        # Add subtle 1px border around each card
        cv2.rectangle(resized, (0, 0), (thumb_w - 1, thumb_height - 1), (50, 50, 50), 1)
        thumbs.append(resized)
        
    if not thumbs:
        return
        
    thumb_w = thumbs[0].shape[1]
    num_images = len(thumbs)
    rows = (num_images + cols - 1) // cols
    
    pad = 14
    header_h = 70
    grid_w = cols * thumb_w + (cols + 1) * pad
    grid_h = header_h + rows * thumb_height + (rows + 1) * pad
    
    canvas = np.full((grid_h, grid_w, 3), 18, dtype=np.uint8)
    
    # Draw header on canvas
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(canvas, "AI HUMAN & FACE DETECTION - IMAGE SET DATASET", (pad + 10, 42), font, 0.8, (0, 220, 255), 2, cv2.LINE_AA)
    subtitle = f"Total Samples: {num_images} | Detected Keypoints: 5 pts per face | Detection Engine: YuNet DNN + YOLOv8"
    cv2.putText(canvas, subtitle, (pad + 10, 62), font, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.line(canvas, (pad, header_h - 2), (grid_w - pad, header_h - 2), (0, 180, 220), 2)
    
    # Place thumbnails
    for idx, thumb in enumerate(thumbs):
        r = idx // cols
        c = idx % cols
        x = pad + c * (thumb_w + pad)
        y = header_h + pad + r * (thumb_height + pad)
        canvas[y:y + thumb_height, x:x + thumb_w] = thumb
        
    cv2.imwrite(output_path, canvas)
    print(f"[+] Consolidated Image Set grid saved to: {output_path}")


def run_pipeline(input_dir: str, output_dir: str, score_threshold: float = 0.65, exclude_list=None):
    """Process all images in input_dir, detect human & face, annotate and save to output_dir."""
    if exclude_list is None:
        # Exclude the second image (WhatsApp Image 2026-10-30 a.jpeg)
        exclude_list = ["WhatsApp Image 2026-10-30 a.jpeg"]
        
    # Model directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, YUNET_FILENAME)
    ensure_model(model_path)
    
    # Initialize YuNet Face Detector
    print(f"[*] Initializing OpenCV YuNet Face Detector (threshold={score_threshold})...")
    face_detector = cv2.FaceDetectorYN.create(
        model=model_path,
        config="",
        input_size=(320, 320),
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000
    )
    
    # Initialize YOLOv8 for Person/Human detection
    yolo_model = None
    if YOLO_AVAILABLE:
        try:
            print("[*] Initializing Ultralytics YOLOv8 Human/Person Detector...")
            yolo_model = YOLO("yolov8n.pt")
        except Exception as e:
            print(f"[!] Warning: Could not load YOLOv8 ({e}). Proceeding with Face Detector only.")
            yolo_model = None
            
    # Clean output directory of old generated images
    if os.path.exists(output_dir):
        print(f"[*] Cleaning previous output images in: {output_dir}")
        for old_file in glob.glob(os.path.join(output_dir, "*")):
            try:
                os.remove(old_file)
            except Exception:
                pass
    os.makedirs(output_dir, exist_ok=True)
    
    # Gather image files
    extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        image_paths.extend(glob.glob(os.path.join(input_dir, ext.upper())))
    image_paths = sorted(list(set(image_paths)))
    
    # Filter out excluded images (e.g. 2nd image)
    filtered_paths = []
    for p in image_paths:
        fname = os.path.basename(p)
        if any(exc.lower() in fname.lower() for exc in exclude_list):
            print(f"[-] Excluding image as requested: {fname}")
            continue
        filtered_paths.append(p)
    image_paths = filtered_paths
    
    if not image_paths:
        print(f"[-] No valid images found in: {input_dir}")
        return
        
    print(f"[+] Processing {len(image_paths)} images (excluding rejected ones).\n")
    print("=" * 80)
    print(f"{'Image Filename':<35} | {'Human %':<10} | {'Face %':<10} | {'Landmarks':<10}")
    print("=" * 80)
    
    records = []
    annotated_saved_paths = []
    
    for idx, img_path in enumerate(image_paths, 1):
        filename = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            print(f"[!] Skipping unreadable image: {filename}")
            continue
            
        h, w, _ = img.shape
        annotated_img = img.copy()
        
        # -------------------------------------------------------------
        # 1. Human / Person Detection via YOLO
        # -------------------------------------------------------------
        human_confidence_pct = None
        human_boxes = []
        if yolo_model is not None:
            try:
                results = yolo_model(img, verbose=False)[0]
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if cls_id == 0:  # Class 0 is 'person'
                        human_conf = conf * 100.0
                        if human_confidence_pct is None or human_conf > human_confidence_pct:
                            human_confidence_pct = human_conf
                        
                        xyxy = box.xyxy[0].cpu().numpy().astype(int)
                        human_boxes.append((xyxy, human_conf))
            except Exception as e:
                pass
        
        # Draw human bounding boxes (cyan with thin outline)
        for xyxy, h_conf in human_boxes:
            px1, py1, px2, py2 = xyxy
            cv2.rectangle(annotated_img, (px1, py1), (px2, py2), (255, 180, 0), 2)
            draw_label_badge(
                annotated_img,
                f"Human: {h_conf:.1f}%",
                (px1, max(0, py1 - 5)),
                bg_color=(35, 25, 15),
                text_color=(255, 210, 80),
                scale=0.55
            )
        
        # -------------------------------------------------------------
        # 2. Face Detection via OpenCV YuNet
        # -------------------------------------------------------------
        face_detector.setInputSize((w, h))
        _, faces = face_detector.detect(img)
        
        primary_face_conf_pct = None
        detected_faces_data = []
        landmarks_count = 0
        
        if faces is not None:
            for face in faces:
                fx, fy, fw, fh = map(int, face[0:4])
                fx1 = max(0, fx)
                fy1 = max(0, fy)
                fx2 = min(w, fx + fw)
                fy2 = min(h, fy + fh)
                
                f_conf = float(face[14]) * 100.0
                if primary_face_conf_pct is None or f_conf > primary_face_conf_pct:
                    primary_face_conf_pct = f_conf
                
                # Face Box + Corner brackets
                cv2.rectangle(annotated_img, (fx1, fy1), (fx2, fy2), (0, 230, 100), 2)
                draw_corner_brackets(annotated_img, (fx1, fy1), (fx2, fy2), color=(0, 255, 180), thickness=3, length=24)
                
                # Badge above face
                face_badge_text = f"Face: {f_conf:.2f}%"
                draw_label_badge(
                    annotated_img,
                    face_badge_text,
                    (fx1, fy1 - 5),
                    bg_color=(10, 35, 15),
                    text_color=(120, 255, 150),
                    scale=0.6,
                    thickness=1
                )
                
                # Extract 5 Facial Landmarks
                landmarks = {
                    "right_eye": (int(face[4]), int(face[5])),
                    "left_eye": (int(face[6]), int(face[7])),
                    "nose_tip": (int(face[8]), int(face[9])),
                    "right_mouth": (int(face[10]), int(face[11])),
                    "left_mouth": (int(face[12]), int(face[13]))
                }
                landmarks_count = 5
                
                # Plot Landmarks with sleek aesthetics
                colors = {
                    "right_eye": (255, 255, 0),   # Cyan/Yellow
                    "left_eye": (255, 255, 0),
                    "nose_tip": (0, 165, 255),    # Orange
                    "right_mouth": (200, 0, 255), # Magenta
                    "left_mouth": (200, 0, 255)
                }
                
                for lm_name, pt in landmarks.items():
                    cv2.circle(annotated_img, pt, 5, colors[lm_name], -1, cv2.LINE_AA)
                    cv2.circle(annotated_img, pt, 7, (255, 255, 255), 1, cv2.LINE_AA)
                
                detected_faces_data.append({
                    "box": {"x": fx1, "y": fy1, "w": fx2 - fx1, "h": fy2 - fy1},
                    "confidence_pct": round(f_conf, 2),
                    "landmarks": landmarks
                })
        
        # -------------------------------------------------------------
        # 3. Add Top HUD Header (Clean without green block)
        # -------------------------------------------------------------
        draw_hud_header(annotated_img, human_confidence_pct, primary_face_conf_pct, landmarks_count)
        
        # Save annotated image
        output_filepath = os.path.join(output_dir, f"detected_{filename}")
        cv2.imwrite(output_filepath, annotated_img)
        annotated_saved_paths.append(output_filepath)
        
        human_str = f"{human_confidence_pct:.1f}%" if human_confidence_pct is not None else "N/A"
        face_str = f"{primary_face_conf_pct:.2f}%" if primary_face_conf_pct is not None else "Not Found"
        lm_str = f"{landmarks_count} points"
        
        print(f"{filename[:33]:<35} | {human_str:<10} | {face_str:<10} | {lm_str:<10}")
        
        records.append({
            "filename": filename,
            "human_confidence_pct": round(human_confidence_pct, 2) if human_confidence_pct is not None else None,
            "face_confidence_pct": round(primary_face_conf_pct, 2) if primary_face_conf_pct is not None else None,
            "detected_faces_count": len(detected_faces_data),
            "faces": detected_faces_data,
            "saved_image_path": output_filepath
        })
        
    print("=" * 80)
    
    # -------------------------------------------------------------
    # 4. Generate Image Set Grid Montage
    # -------------------------------------------------------------
    image_set_path = os.path.join(output_dir, "image_set_grid.jpg")
    create_image_set_grid(annotated_saved_paths, image_set_path, cols=4, thumb_height=750)
    
    # -------------------------------------------------------------
    # 5. Save JSON and CSV Reports
    # -------------------------------------------------------------
    json_path = os.path.join(output_dir, "detection_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
        
    csv_path = os.path.join(output_dir, "detection_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Filename", "Human_Confidence_%", "Face_Confidence_%", "Faces_Detected", "Saved_Image"])
        for r in records:
            writer.writerow([
                r["filename"],
                r["human_confidence_pct"],
                r["face_confidence_pct"],
                r["detected_faces_count"],
                os.path.basename(r["saved_image_path"])
            ])
            
    print(f"\n[+] Processing Complete!")
    print(f"[+] Annotated images saved to:     {output_dir}")
    print(f"[+] Consolidated Image Set grid:  {image_set_path}")
    print(f"[+] Detailed JSON report:          {json_path}")
    print(f"[+] Summary CSV report:            {csv_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Human Face and Person Detection Pipeline")
    default_input = r"c:\Users\MITHUN\Desktop\STUDIES\PROJECT\1.Crime Abstractor\Paper works\Photo\Sir and mam"
    default_output = r"c:\Users\MITHUN\Desktop\STUDIES\PROJECT\1.Crime Abstractor\Paper works\Code\Saved_images"
    
    parser.add_argument("--input", "-i", type=str, default=default_input, help="Input directory containing photos")
    parser.add_argument("--output", "-o", type=str, default=default_output, help="Output directory to save images")
    parser.add_argument("--threshold", "-t", type=float, default=0.65, help="Face detection score threshold (0.0 - 1.0)")
    
    args = parser.parse_args()
    run_pipeline(args.input, args.output, args.threshold)


if __name__ == "__main__":
    main()
