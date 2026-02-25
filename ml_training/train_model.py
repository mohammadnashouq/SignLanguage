"""
Arabic Sign Language Model Training

This script trains a neural network classifier for Arabic Sign Language recognition.
Two model architectures are supported:
1. Landmark-based: Dense network on MediaPipe hand landmarks (fast, lightweight)
2. Image-based: MobileNetV2 fine-tuning on hand images (more accurate, larger)

The landmark-based model is recommended for mobile deployment.
"""

import os
import json
import numpy as np

# Use Keras 3 directly (TensorFlow 2.16+ uses Keras 3)
import keras
from keras import layers
from keras import Model
from keras.applications import MobileNetV2
from keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard

# Set TensorFlow as Keras backend
os.environ['KERAS_BACKEND'] = 'tensorflow'
import tensorflow as tf
from pathlib import Path
from datetime import datetime
from typing import Tuple, Optional

# Configuration
CONFIG = {
    # Model settings
    "model_type": "landmark",  # "landmark" or "image"
    "num_landmarks": 21,
    "landmark_dims": 3,
    
    # Training settings
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.001,
    "early_stopping_patience": 15,
    "reduce_lr_patience": 5,
    
    # Regularization
    "dropout_rate": 0.3,
    "l2_regularization": 0.001,
}

def create_landmark_model(num_classes: int, input_shape: Tuple[int] = (63,)) -> Model:
    """
    Create a dense neural network for landmark-based classification.
    
    This model takes flattened hand landmarks (21 * 3 = 63 features) as input
    and outputs class probabilities.
    
    Args:
        num_classes: Number of output classes (Arabic letters/words)
        input_shape: Shape of input features
    
    Returns:
        Compiled Keras model
    """
    inputs = keras.Input(shape=input_shape, name="landmark_input")
    
    # Dense layers with batch normalization and dropout
    x = layers.Dense(256, kernel_regularizer=keras.regularizers.l2(CONFIG["l2_regularization"]))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(CONFIG["dropout_rate"])(x)
    
    x = layers.Dense(128, kernel_regularizer=keras.regularizers.l2(CONFIG["l2_regularization"]))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(CONFIG["dropout_rate"])(x)
    
    x = layers.Dense(64, kernel_regularizer=keras.regularizers.l2(CONFIG["l2_regularization"]))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(CONFIG["dropout_rate"] * 0.5)(x)
    
    # Output layer
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="ArSL_Landmark_Classifier")
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model

def create_mobilenet_model(num_classes: int, input_shape: Tuple[int, int, int] = (224, 224, 3)) -> Model:
    """
    Create a MobileNetV2-based model for image classification.
    
    Uses transfer learning from ImageNet weights with fine-tuning.
    
    Args:
        num_classes: Number of output classes
        input_shape: Input image shape (H, W, C)
    
    Returns:
        Compiled Keras model
    """
    # Load pre-trained MobileNetV2
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet"
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    # Add classification head
    inputs = keras.Input(shape=input_shape, name="image_input")
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(CONFIG["dropout_rate"])(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="ArSL_MobileNet_Classifier")
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"] * 0.1),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    return model

def load_data(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """
    Load preprocessed training data.
    
    Args:
        data_dir: Path to processed data directory
    
    Returns:
        X_train, X_val, y_train, y_val, class_names
    """
    print(f"Loading data from {data_dir}")
    
    X_train = np.load(data_dir / "X_train.npy")
    X_val = np.load(data_dir / "X_val.npy")
    y_train = np.load(data_dir / "y_train.npy")
    y_val = np.load(data_dir / "y_val.npy")
    
    with open(data_dir / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)
    
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Number of classes: {len(class_names)}")
    print(f"Feature shape: {X_train.shape[1:]}")
    
    return X_train, X_val, y_train, y_val, class_names

def get_callbacks(output_dir: Path, model_name: str) -> list:
    """
    Create training callbacks.
    
    Args:
        output_dir: Directory to save checkpoints and logs
        model_name: Name for the model files
    
    Returns:
        List of Keras callbacks
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    callbacks = [
        # Save best model
        ModelCheckpoint(
            filepath=str(output_dir / f"{model_name}_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        
        # Early stopping
        EarlyStopping(
            monitor="val_loss",
            patience=CONFIG["early_stopping_patience"],
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=CONFIG["reduce_lr_patience"],
            min_lr=1e-7,
            verbose=1
        ),
        
        # TensorBoard logging
        TensorBoard(
            log_dir=str(output_dir / "logs" / datetime.now().strftime("%Y%m%d-%H%M%S")),
            histogram_freq=1
        )
    ]
    
    return callbacks

def train_model(
    model: Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    output_dir: Path,
    model_name: str
) -> dict:
    """
    Train the model.
    
    Args:
        model: Keras model to train
        X_train, y_train: Training data
        X_val, y_val: Validation data
        output_dir: Output directory for checkpoints
        model_name: Name for model files
    
    Returns:
        Training history dictionary
    """
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    print(model.summary())
    
    callbacks = get_callbacks(output_dir, model_name)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=CONFIG["batch_size"],
        epochs=CONFIG["epochs"],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(output_dir / f"{model_name}_final.keras")
    
    # Save training history
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(output_dir / f"{model_name}_history.json", "w") as f:
        json.dump(history_dict, f, indent=2)
    
    return history.history

def evaluate_model(model: Model, X_val: np.ndarray, y_val: np.ndarray, class_names: list):
    """
    Evaluate the trained model and print metrics.
    """
    print("\n" + "="*60)
    print("Model Evaluation")
    print("="*60)
    
    # Overall accuracy
    loss, accuracy = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Loss: {loss:.4f}")
    print(f"Validation Accuracy: {accuracy:.4f}")
    
    # Per-class accuracy
    predictions = model.predict(X_val, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    print("\nPer-class accuracy (top 10):")
    from collections import Counter
    
    correct_per_class = Counter()
    total_per_class = Counter()
    
    for true, pred in zip(y_val, predicted_classes):
        total_per_class[true] += 1
        if true == pred:
            correct_per_class[true] += 1
    
    class_accuracies = []
    for i, name in enumerate(class_names):
        if total_per_class[i] > 0:
            acc = correct_per_class[i] / total_per_class[i]
            class_accuracies.append((name, acc, total_per_class[i]))
    
    # Sort by accuracy
    class_accuracies.sort(key=lambda x: x[1], reverse=True)
    for name, acc, count in class_accuracies[:10]:
        print(f"  {name}: {acc:.2%} ({count} samples)")
    
    return accuracy

def main():
    """Main training pipeline."""
    print("="*60)
    print("Arabic Sign Language Model Training")
    print("="*60)
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    data_dir = base_dir / "data" / "processed"
    output_dir = base_dir / "models"
    
    # Check for data
    if not (data_dir / "X_train.npy").exists():
        print(f"Error: Training data not found in {data_dir}")
        print("Please run data_preprocessing.py first.")
        
        # Create sample data for testing
        print("\nCreating sample data for testing...")
        create_sample_data(data_dir)
    
    # Load data
    X_train, X_val, y_train, y_val, class_names = load_data(data_dir)
    num_classes = len(class_names)
    
    # Create model
    if CONFIG["model_type"] == "landmark":
        print("\nCreating Landmark-based model...")
        model = create_landmark_model(num_classes)
        model_name = "arsl_landmark"
    else:
        print("\nCreating MobileNetV2-based model...")
        model = create_mobilenet_model(num_classes)
        model_name = "arsl_mobilenet"
    
    # Train
    history = train_model(
        model, X_train, y_train, X_val, y_val,
        output_dir, model_name
    )
    
    # Evaluate
    evaluate_model(model, X_val, y_val, class_names)
    
    print("\n" + "="*60)
    print("Training complete!")
    print(f"Models saved to: {output_dir}")
    print("="*60)
    print("\nNext step: Run export_tflite.py to convert the model for mobile deployment.")

def create_sample_data(data_dir: Path):
    """Create sample data for testing the training pipeline."""
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample configuration
    num_samples = 1000
    num_classes = 32
    feature_dim = 63  # 21 landmarks * 3 coordinates
    
    # Generate random data
    np.random.seed(42)
    X = np.random.randn(num_samples, feature_dim).astype(np.float32)
    y = np.random.randint(0, num_classes, num_samples)
    
    # Split
    split_idx = int(0.8 * num_samples)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Save
    np.save(data_dir / "X_train.npy", X_train)
    np.save(data_dir / "X_val.npy", X_val)
    np.save(data_dir / "y_train.npy", y_train)
    np.save(data_dir / "y_val.npy", y_val)
    
    # Class names
    class_names = [
        'alef', 'ba', 'ta', 'tha', 'jeem', 'hha', 'kha', 'dal',
        'thal', 'ra', 'zay', 'seen', 'sheen', 'sad', 'dad', 'taa',
        'dhaa', 'ain', 'ghain', 'fa', 'qaf', 'kaf', 'lam', 'meem',
        'noon', 'ha', 'waw', 'ya', 'hamza', 'lam_alef', 'taa_marbuta', 'alef_maqsura'
    ]
    
    with open(data_dir / "class_names.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f, ensure_ascii=False, indent=2)
    
    # Labels
    arabic_letters = [
        'ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د',
        'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط',
        'ظ', 'ع', 'غ', 'ف', 'ق', 'ك', 'ل', 'م',
        'ن', 'ه', 'و', 'ي', 'ء', 'لا', 'ة', 'ى'
    ]
    with open(data_dir / "labels.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(arabic_letters))
    
    print(f"Sample data created in {data_dir}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Validation samples: {len(X_val)}")
    print(f"  Classes: {num_classes}")

if __name__ == "__main__":
    main()
