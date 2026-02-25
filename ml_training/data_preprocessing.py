"""
Arabic Sign Language Data Preprocessing

This script processes raw sign language images and extracts hand landmarks
using MediaPipe for training the classifier model.
"""

import os
import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
import json
from typing import Tuple, List, Optional

print(f"MediaPipe version: {mp.__version__}")

# MediaPipe setup - using solutions API
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Configuration
CONFIG = {
    "image_size": (224, 224),
    "num_landmarks": 21,
    "landmark_dims": 3,
    "min_detection_confidence": 0.5,
    "min_tracking_confidence": 0.5,
}

def get_arabic_letter_mapping() -> dict:
    """Returns mapping of folder names to Arabic letters."""
    return {
        'aleff': 'ا', 'bb': 'ب', 'ta': 'ت', 'thaa': 'ث',
        'jeem': 'ج', 'haa': 'ح', 'khaa': 'خ', 'dal': 'د',
        'thal': 'ذ', 'ra': 'ر', 'zay': 'ز', 'seen': 'س',
        'sheen': 'ش', 'saad': 'ص', 'dhad': 'ض', 'taa': 'ط',
        'dha': 'ظ', 'ain': 'ع', 'ghain': 'غ', 'fa': 'ف',
        'gaaf': 'ق', 'kaaf': 'ك', 'laam': 'ل', 'meem': 'م',
        'nun': 'ن', 'ha': 'ه', 'waw': 'و', 'yaa': 'ي',
        'hamza': 'ء', 'la': 'لا', 'al': 'ال',
        'alef': 'ا', 'ba': 'ب', 'tha': 'ث', 'hha': 'ح',
        'kha': 'خ', 'zain': 'ز', 'sad': 'ص', 'dad': 'ض',
        'dhaa': 'ظ', 'qaf': 'ق', 'kaf': 'ك', 'lam': 'ل',
        'noon': 'ن', 'ya': 'ي', 'lam_alef': 'لا',
        '0': '٠', '1': '١', '2': '٢', '3': '٣', '4': '٤',
        '5': '٥', '6': '٦', '7': '٧', '8': '٨', '9': '٩',
    }

def extract_landmarks(image: np.ndarray, hands_detector) -> Optional[np.ndarray]:
    """Extract hand landmarks from an image using MediaPipe."""
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Process the image
    results = hands_detector.process(image_rgb)
    
    if not results.multi_hand_landmarks:
        return None
    
    # Get the first detected hand
    hand_landmarks = results.multi_hand_landmarks[0]
    
    # Extract landmarks as numpy array
    landmarks = np.array([
        [lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark
    ], dtype=np.float32)
    
    # Normalize landmarks relative to wrist (landmark 0)
    wrist = landmarks[0]
    landmarks_normalized = landmarks - wrist
    
    # Scale normalization (based on hand size)
    middle_mcp = landmarks_normalized[9]
    scale = np.linalg.norm(middle_mcp)
    if scale > 0:
        landmarks_normalized = landmarks_normalized / scale
    
    # Flatten to 1D array
    return landmarks_normalized.flatten()

def load_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load and preprocess the dataset."""
    print(f"Loading dataset from: {data_dir}")
    
    # Get class directories
    class_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    
    print(f"Found {len(class_names)} classes: {class_names}")
    
    X_list = []
    y_list = []
    skipped = 0
    
    # Initialize MediaPipe
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=CONFIG["min_detection_confidence"]
    ) as hands:
        
        for class_idx, class_dir in enumerate(class_dirs):
            # Get image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(class_dir.glob(ext))
            
            if not image_files:
                print(f"Warning: No images found in {class_dir}")
                continue
            
            print(f"\nProcessing class {class_idx + 1}/{len(class_dirs)}: {class_dir.name} ({len(image_files)} images)")
            
            for image_path in tqdm(image_files, desc=f"  {class_dir.name}", leave=False):
                try:
                    # Load image
                    image = cv2.imread(str(image_path))
                    if image is None:
                        skipped += 1
                        continue
                    
                    # Extract landmarks
                    features = extract_landmarks(image, hands)
                    if features is not None:
                        X_list.append(features)
                        y_list.append(class_idx)
                    else:
                        skipped += 1
                        
                except Exception as e:
                    skipped += 1
                    continue
    
    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    
    print(f"\n\nDataset loaded:")
    print(f"  Total samples: {len(X)}")
    print(f"  Skipped (no hand detected): {skipped}")
    print(f"  Feature shape: {X.shape}")
    print(f"  Classes: {len(class_names)}")
    
    return X, y, class_names

def augment_landmarks(landmarks: np.ndarray) -> List[np.ndarray]:
    """Augment landmark data with transformations."""
    augmented = [landmarks]
    
    # Reshape to (21, 3)
    lm = landmarks.reshape(21, 3)
    
    # Horizontal flip (mirror)
    lm_flipped = lm.copy()
    lm_flipped[:, 0] = -lm_flipped[:, 0]
    augmented.append(lm_flipped.flatten().astype(np.float32))
    
    # Small rotations
    for angle in [-10, 10]:
        theta = np.radians(angle)
        rotation_matrix = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=np.float32)
        lm_rotated = lm @ rotation_matrix.T
        augmented.append(lm_rotated.flatten().astype(np.float32))
    
    # Add noise
    noise = np.random.normal(0, 0.02, landmarks.shape).astype(np.float32)
    augmented.append((landmarks + noise).astype(np.float32))
    
    return augmented

def save_processed_data(X, y, class_names, output_dir, split_ratio=0.2):
    """Save processed data with train/validation split."""
    from sklearn.model_selection import train_test_split
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=split_ratio, random_state=42, stratify=y
    )
    
    # Save as numpy arrays
    np.save(output_dir / "X_train.npy", X_train)
    np.save(output_dir / "X_val.npy", X_val)
    np.save(output_dir / "y_train.npy", y_train)
    np.save(output_dir / "y_val.npy", y_val)
    
    # Save class names
    with open(output_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    
    # Save labels.txt for TFLite
    arabic_mapping = get_arabic_letter_mapping()
    labels = [arabic_mapping.get(name, name) for name in class_names]
    with open(output_dir / "labels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(labels))
    
    print(f"\nData saved to {output_dir}:")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")

def main():
    """Main preprocessing pipeline."""
    print("="*60)
    print("Arabic Sign Language Data Preprocessing")
    print("="*60)
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    raw_dir = base_dir / "data" / "raw"
    processed_dir = base_dir / "data" / "processed"
    
    # Check for dataset
    if not raw_dir.exists():
        print(f"Error: Raw data directory not found: {raw_dir}")
        return
    
    # Use raw_dir directly since class folders are inside it
    data_dir = raw_dir
    print(f"Using data directory: {data_dir}")
    
    # Process dataset
    print("\n--- Processing Dataset ---")
    X, y, class_names = load_dataset(data_dir)
    
    if len(X) == 0:
        print("No data processed. Please check your dataset.")
        return
    
    # Augment data
    print("\nAugmenting data...")
    X_augmented = []
    y_augmented = []
    for i in tqdm(range(len(X)), desc="Augmenting"):
        augmented_samples = augment_landmarks(X[i])
        X_augmented.extend(augmented_samples)
        y_augmented.extend([y[i]] * len(augmented_samples))
    
    X_augmented = np.array(X_augmented, dtype=np.float32)
    y_augmented = np.array(y_augmented, dtype=np.int32)
    print(f"Augmented dataset size: {len(X_augmented)}")
    
    # Save processed data
    save_processed_data(X_augmented, y_augmented, class_names, processed_dir)
    
    print("\n" + "="*60)
    print("Preprocessing complete!")
    print("="*60)

if __name__ == "__main__":
    main()
