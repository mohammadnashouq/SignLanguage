"""
Real-time Arabic Sign Language Recognition Demo

This script uses:
- OpenCV for camera capture and display
- MediaPipe for hand landmark detection
- TensorFlow Lite for sign classification
- PIL/Pillow for Arabic text rendering

Shows:
- Live camera feed with hand landmarks drawn
- Predicted Arabic letter and confidence
- Normalized landmark values sent to the model
"""

import sys
import io
import os

# Fix Windows console encoding for Arabic text
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
import time

# For Arabic text rendering
from PIL import Image, ImageDraw, ImageFont

# Try to import TFLite interpreter
try:
    import tensorflow as tf
    USE_TF = True
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite
        USE_TF = False
    except ImportError:
        print("Please install tensorflow or tflite-runtime")
        exit(1)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configuration
CONFIG = {
    "camera_id": 0,  # Change if you have multiple cameras
    "camera_width": 1280,
    "camera_height": 720,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
    "model_path": None,  # Will be set dynamically
    "labels_path": None,  # Will be set dynamically
}

# Colors (BGR format for OpenCV)
COLORS = {
    "background": (30, 30, 30),
    "text_primary": (255, 255, 255),
    "text_secondary": (180, 180, 180),
    "accent": (170, 212, 0),  # Green-cyan
    "accent_secondary": (237, 58, 124),  # Purple-pink
    "warning": (11, 158, 245),  # Orange
    "panel_bg": (50, 50, 50),
}


def find_arabic_font():
    """Find an Arabic-supporting font on the system."""
    # Common Arabic font paths on Windows
    font_paths = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/arialuni.ttf",  # Arial Unicode
        "C:/Windows/Fonts/tahoma.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/times.ttf",
    ]
    
    for path in font_paths:
        if os.path.exists(path):
            return path
    
    return None


def find_model_and_labels():
    """Find the TFLite model and labels file."""
    base_dir = Path(__file__).parent.parent
    
    # Possible model locations
    model_paths = [
        base_dir / "assets" / "models" / "arsl_model.tflite",
        base_dir / "models" / "arsl_model.tflite",
        Path(__file__).parent / "models" / "arsl_model.tflite",
    ]
    
    labels_paths = [
        base_dir / "assets" / "models" / "labels.txt",
        base_dir / "models" / "labels.txt",
        base_dir / "data" / "processed" / "labels.txt",
        Path(__file__).parent / "models" / "labels.txt",
    ]
    
    model_path = None
    labels_path = None
    
    for path in model_paths:
        if path.exists():
            model_path = path
            break
    
    for path in labels_paths:
        if path.exists():
            labels_path = path
            break
    
    return model_path, labels_path


def load_labels(labels_path):
    """Load class labels from file."""
    with open(labels_path, 'r', encoding='utf-8') as f:
        labels = [line.strip() for line in f if line.strip()]
    return labels


def load_tflite_model(model_path):
    """Load TFLite model."""
    if USE_TF:
        interpreter = tf.lite.Interpreter(model_path=str(model_path))
    else:
        interpreter = tflite.Interpreter(model_path=str(model_path))
    
    interpreter.allocate_tensors()
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"Model loaded: {model_path}")
    print(f"Input shape: {input_details[0]['shape']}")
    print(f"Output shape: {output_details[0]['shape']}")
    
    return interpreter, input_details, output_details


def extract_and_normalize_landmarks(hand_landmarks):
    """
    Extract and normalize hand landmarks.
    
    This MUST match the normalization used during training:
    1. Extract 21 landmarks (x, y, z)
    2. Center at wrist (landmark 0)
    3. Scale by distance to middle finger MCP (landmark 9)
    4. Flatten to 63 values
    """
    # Extract landmarks as numpy array
    landmarks = np.array([
        [lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark
    ], dtype=np.float32)
    
    # Normalize relative to wrist (landmark 0)
    wrist = landmarks[0].copy()
    landmarks_normalized = landmarks - wrist
    
    # Scale by distance to middle finger MCP (landmark 9)
    middle_mcp = landmarks_normalized[9]
    scale = np.linalg.norm(middle_mcp)
    
    if scale > 0.001:  # Avoid division by zero
        landmarks_normalized = landmarks_normalized / scale
    
    # Flatten to 1D array (63 values)
    return landmarks_normalized.flatten(), landmarks_normalized


def classify_landmarks(interpreter, input_details, output_details, landmarks_flat):
    """Run TFLite inference on normalized landmarks."""
    # Prepare input
    input_data = np.array([landmarks_flat], dtype=np.float32)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    probabilities = output_data[0]
    
    # Get best prediction
    best_idx = np.argmax(probabilities)
    best_confidence = probabilities[best_idx]
    
    # Get top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]
    top_predictions = [(idx, probabilities[idx]) for idx in top_indices]
    
    return best_idx, best_confidence, top_predictions, probabilities


def put_arabic_text(frame, text, position, font_path, font_size, color):
    """
    Draw Arabic text on OpenCV frame using PIL.
    
    Args:
        frame: OpenCV BGR image
        text: Arabic text to draw
        position: (x, y) position
        font_path: Path to TTF font file
        font_size: Font size
        color: BGR color tuple
    
    Returns:
        Modified frame
    """
    # Convert OpenCV BGR to PIL RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(pil_image)
    
    # Load font
    try:
        font = ImageFont.truetype(font_path, font_size)
    except:
        font = ImageFont.load_default()
    
    # Convert BGR to RGB for PIL
    rgb_color = (color[2], color[1], color[0])
    
    # Draw text
    draw.text(position, text, font=font, fill=rgb_color)
    
    # Convert back to OpenCV BGR
    frame_with_text = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    
    return frame_with_text


def draw_info_panel(frame, landmarks_normalized, best_label, confidence, top_predictions, labels, fps, font_path):
    """Draw information panel on the frame."""
    h, w = frame.shape[:2]
    panel_width = 450
    panel_x = w - panel_width - 10
    
    # Semi-transparent panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, 10), (w - 10, h - 10), COLORS["panel_bg"], -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    # Panel border
    cv2.rectangle(frame, (panel_x, 10), (w - 10, h - 10), COLORS["accent"], 2)
    
    y_offset = 40
    line_height = 30
    
    # Title
    cv2.putText(frame, "ArSL Recognition Demo", (panel_x + 20, y_offset), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS["accent"], 2)
    y_offset += line_height + 10
    
    # FPS
    cv2.putText(frame, f"FPS: {fps:.1f}", (panel_x + 20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text_secondary"], 1)
    y_offset += line_height + 20
    
    # Main prediction section
    cv2.putText(frame, "PREDICTED SIGN:", (panel_x + 20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS["text_secondary"], 1)
    y_offset += 10
    
    if best_label:
        # Draw large box for the letter
        letter_box_x = panel_x + 20
        letter_box_y = y_offset
        letter_box_size = 120
        
        # Draw box background
        cv2.rectangle(frame, 
                      (letter_box_x, letter_box_y), 
                      (letter_box_x + letter_box_size, letter_box_y + letter_box_size),
                      (70, 70, 70), -1)
        cv2.rectangle(frame, 
                      (letter_box_x, letter_box_y), 
                      (letter_box_x + letter_box_size, letter_box_y + letter_box_size),
                      COLORS["accent"], 3)
        
        # Draw the Arabic letter using PIL
        frame = put_arabic_text(
            frame, 
            best_label, 
            (letter_box_x + 25, letter_box_y + 10),
            font_path,
            80,
            COLORS["accent"]
        )
        
        # Confidence info next to the letter box
        info_x = letter_box_x + letter_box_size + 20
        
        cv2.putText(frame, "Confidence:", (info_x, letter_box_y + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text_secondary"], 1)
        
        # Confidence percentage
        conf_color = (0, 255, 0) if confidence > 0.7 else ((0, 255, 255) if confidence > 0.4 else (0, 0, 255))
        cv2.putText(frame, f"{confidence*100:.1f}%", (info_x, letter_box_y + 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, conf_color, 2)
        
        # Confidence bar
        bar_width = 150
        bar_height = 15
        bar_y = letter_box_y + 80
        conf_width = int(bar_width * confidence)
        
        cv2.rectangle(frame, (info_x, bar_y), (info_x + bar_width, bar_y + bar_height),
                      COLORS["text_secondary"], 1)
        cv2.rectangle(frame, (info_x, bar_y), (info_x + conf_width, bar_y + bar_height),
                      conf_color, -1)
        
        y_offset = letter_box_y + letter_box_size + 30
    else:
        cv2.putText(frame, "No hand detected", (panel_x + 20, y_offset + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS["warning"], 2)
        y_offset += 100
    
    # Separator line
    cv2.line(frame, (panel_x + 20, y_offset), (w - 30, y_offset), COLORS["text_secondary"], 1)
    y_offset += 20
    
    # Top 3 predictions
    cv2.putText(frame, "Top 3 Predictions:", (panel_x + 20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS["text_secondary"], 1)
    y_offset += 30
    
    for i, (idx, conf) in enumerate(top_predictions):
        label = labels[idx] if idx < len(labels) else f"Class {idx}"
        
        # Draw rank
        rank_color = COLORS["accent"] if i == 0 else COLORS["text_primary"]
        cv2.putText(frame, f"{i+1}.", (panel_x + 30, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rank_color, 1)
        
        # Draw Arabic letter using PIL
        frame = put_arabic_text(
            frame, 
            label, 
            (panel_x + 55, y_offset - 18),
            font_path,
            24,
            rank_color
        )
        
        # Draw confidence
        cv2.putText(frame, f": {conf*100:.1f}%", (panel_x + 90, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, rank_color, 1)
        
        # Mini confidence bar
        mini_bar_x = panel_x + 170
        mini_bar_width = 100
        mini_bar_height = 10
        mini_conf_width = int(mini_bar_width * conf)
        
        cv2.rectangle(frame, (mini_bar_x, y_offset - 10), 
                      (mini_bar_x + mini_bar_width, y_offset - 10 + mini_bar_height),
                      (80, 80, 80), -1)
        cv2.rectangle(frame, (mini_bar_x, y_offset - 10), 
                      (mini_bar_x + mini_conf_width, y_offset - 10 + mini_bar_height),
                      rank_color, -1)
        
        y_offset += 30
    
    # Separator line
    y_offset += 10
    cv2.line(frame, (panel_x + 20, y_offset), (w - 30, y_offset), COLORS["text_secondary"], 1)
    y_offset += 20
    
    # Landmark values
    cv2.putText(frame, "Key Landmark Values (normalized):", (panel_x + 20, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS["text_secondary"], 1)
    y_offset += 25
    
    if landmarks_normalized is not None:
        landmark_names = ["Wrist", "Thumb TIP", "Index TIP", "Middle TIP", "Ring TIP", "Pinky TIP"]
        key_indices = [0, 4, 8, 12, 16, 20]  # Wrist and fingertips
        
        for i, name in zip(key_indices, landmark_names):
            if y_offset > h - 50:
                break
            x, y, z = landmarks_normalized[i]
            text = f"{name}: ({x:+.2f}, {y:+.2f}, {z:+.2f})"
            cv2.putText(frame, text, (panel_x + 30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["text_secondary"], 1)
            y_offset += 18
    
    # Instructions at bottom
    cv2.putText(frame, "Q: Quit | SPACE: Pause | S: Screenshot", (panel_x + 20, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLORS["text_secondary"], 1)
    
    return frame


def draw_hand_landmarks(frame, hand_landmarks, handedness):
    """Draw hand landmarks with custom styling."""
    # Draw MediaPipe landmarks
    mp_drawing.draw_landmarks(
        frame,
        hand_landmarks,
        mp_hands.HAND_CONNECTIONS,
        mp_drawing_styles.get_default_hand_landmarks_style(),
        mp_drawing_styles.get_default_hand_connections_style()
    )
    
    # Draw landmark indices for key points
    h, w = frame.shape[:2]
    for idx, landmark in enumerate(hand_landmarks.landmark):
        cx, cy = int(landmark.x * w), int(landmark.y * h)
        # Only draw indices for key landmarks (wrist and fingertips)
        if idx in [0, 4, 8, 12, 16, 20]:
            cv2.circle(frame, (cx, cy), 8, (0, 255, 255), -1)
            cv2.putText(frame, str(idx), (cx + 10, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
    
    # Draw handedness label
    if handedness:
        hand_label = handedness.classification[0].label
        hand_score = handedness.classification[0].score
        cv2.putText(frame, f"{hand_label} Hand ({hand_score:.0%})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS["accent"], 2)
    
    return frame


def main():
    """Main function to run real-time demo."""
    print("=" * 60)
    print("Arabic Sign Language Real-time Recognition Demo")
    print("=" * 60)
    
    # Find Arabic font
    font_path = find_arabic_font()
    if font_path:
        print(f"Using font: {font_path}")
    else:
        print("WARNING: No suitable font found for Arabic text")
        font_path = "arial.ttf"  # Fallback
    
    # Find model and labels
    model_path, labels_path = find_model_and_labels()
    
    if model_path is None:
        print("ERROR: Could not find TFLite model!")
        print("Please ensure arsl_model.tflite exists in assets/models/ or models/")
        return
    
    if labels_path is None:
        print("ERROR: Could not find labels file!")
        print("Please ensure labels.txt exists in assets/models/ or models/")
        return
    
    print(f"Model: {model_path}")
    print(f"Labels: {labels_path}")
    
    # Load model and labels
    interpreter, input_details, output_details = load_tflite_model(model_path)
    labels = load_labels(labels_path)
    print(f"Loaded {len(labels)} labels")
    for i, label in enumerate(labels):
        print(f"  {i}: {label}")
    
    # Initialize camera
    print(f"\nInitializing camera {CONFIG['camera_id']}...")
    cap = cv2.VideoCapture(CONFIG["camera_id"])
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG["camera_width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG["camera_height"])
    
    if not cap.isOpened():
        print("ERROR: Could not open camera!")
        return
    
    print("Camera initialized successfully")
    print("\nControls:")
    print("  Q or ESC - Quit")
    print("  SPACE - Pause/Resume")
    print("  S - Save screenshot")
    print("-" * 60)
    
    # Initialize MediaPipe Hands
    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=CONFIG["min_detection_confidence"],
        min_tracking_confidence=CONFIG["min_tracking_confidence"]
    )
    
    # FPS calculation
    fps_counter = 0
    fps_start_time = time.time()
    fps = 0
    
    paused = False
    frame_count = 0
    last_frame = None
    
    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to grab frame")
                    break
                
                # Flip horizontally for selfie-view
                frame = cv2.flip(frame, 1)
                last_frame = frame.copy()
                
                # Convert BGR to RGB for MediaPipe
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Process with MediaPipe
                results = hands.process(frame_rgb)
                
                # Variables for drawing
                best_label = None
                confidence = 0
                top_predictions = []
                landmarks_normalized = None
                
                if results.multi_hand_landmarks:
                    for hand_landmarks, handedness in zip(
                        results.multi_hand_landmarks, 
                        results.multi_handedness
                    ):
                        # Draw landmarks
                        frame = draw_hand_landmarks(frame, hand_landmarks, handedness)
                        
                        # Extract and normalize landmarks
                        landmarks_flat, landmarks_normalized = extract_and_normalize_landmarks(hand_landmarks)
                        
                        # Classify
                        best_idx, confidence, top_predictions, _ = classify_landmarks(
                            interpreter, input_details, output_details, landmarks_flat
                        )
                        
                        best_label = labels[best_idx] if best_idx < len(labels) else f"Class {best_idx}"
                        
                        # Print prediction to console
                        print(f"Prediction: {best_label} ({confidence*100:.1f}%)")
                        
                        # Only process first hand
                        break
                
                # Draw info panel
                frame = draw_info_panel(
                    frame, landmarks_normalized, best_label, confidence, 
                    top_predictions, labels, fps, font_path
                )
                
                # Calculate FPS
                fps_counter += 1
                if fps_counter >= 30:
                    elapsed = time.time() - fps_start_time
                    fps = fps_counter / elapsed
                    fps_counter = 0
                    fps_start_time = time.time()
            else:
                frame = last_frame.copy() if last_frame is not None else np.zeros((720, 1280, 3), dtype=np.uint8)
                cv2.putText(frame, "PAUSED", (frame.shape[1]//2 - 100, frame.shape[0]//2),
                            cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            
            # Show frame
            cv2.imshow("ArSL Recognition - Arabic Sign Language", frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q') or key == 27:  # Q or ESC
                break
            elif key == ord(' '):  # Space
                paused = not paused
                print("Paused" if paused else "Resumed")
            elif key == ord('s'):  # Save screenshot
                screenshot_path = f"screenshot_{frame_count}.png"
                cv2.imwrite(screenshot_path, frame)
                print(f"Screenshot saved: {screenshot_path}")
            
            frame_count += 1
    
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    
    finally:
        # Cleanup
        cap.release()
        hands.close()
        cv2.destroyAllWindows()
        print("\nDemo ended")


if __name__ == "__main__":
    main()
