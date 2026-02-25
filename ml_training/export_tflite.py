"""
TensorFlow Lite Model Export

This script converts trained Keras models to TensorFlow Lite format
for deployment on Android devices.

Features:
- Quantization options for smaller model size
- Metadata embedding for Flutter integration
- Validation of converted model
"""

import os
os.environ['KERAS_BACKEND'] = 'tensorflow'

import json
import numpy as np
import tensorflow as tf
import keras
from pathlib import Path
from typing import Optional
import shutil

# Configuration
CONFIG = {
    # Quantization options
    "quantization": "float16",  # "none", "float16", "int8"
    
    # Model paths
    "model_name": "arsl_landmark",
    
    # Output settings
    "output_name": "arsl_model.tflite",
}

def convert_to_tflite(
    model_path: Path,
    output_path: Path,
    quantization: str = "float16",
    representative_data: Optional[np.ndarray] = None
) -> bool:
    """
    Convert Keras model to TensorFlow Lite format.
    
    Args:
        model_path: Path to saved Keras model (.keras or SavedModel)
        output_path: Path for output .tflite file
        quantization: Quantization type ("none", "float16", "int8")
        representative_data: Sample data for int8 quantization
    
    Returns:
        True if conversion successful
    """
    print(f"Loading model from: {model_path}")
    
    # Load model
    model = keras.saving.load_model(model_path)
    print(f"Model loaded: {model.name}")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    
    # Export to SavedModel format first (workaround for Keras 3 / TFLite compatibility)
    import tempfile
    saved_model_dir = tempfile.mkdtemp()
    print(f"Exporting to SavedModel format: {saved_model_dir}")
    model.export(saved_model_dir, format='tf_saved_model')
    
    # Create converter from SavedModel
    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    
    # Apply quantization
    if quantization == "float16":
        print("Applying float16 quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
        
    elif quantization == "int8":
        print("Applying int8 quantization...")
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        if representative_data is not None:
            def representative_dataset():
                for i in range(min(100, len(representative_data))):
                    yield [representative_data[i:i+1].astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
    else:
        print("No quantization applied (float32)")
    
    # Convert
    print("Converting model...")
    try:
        tflite_model = converter.convert()
    except Exception as e:
        print(f"Conversion error: {e}")
        return False
    
    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(tflite_model)
    
    # Report size
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nModel saved: {output_path}")
    print(f"Model size: {size_mb:.2f} MB")
    
    return True

def validate_tflite_model(
    tflite_path: Path,
    sample_input: Optional[np.ndarray] = None
) -> bool:
    """
    Validate the converted TFLite model.
    
    Args:
        tflite_path: Path to .tflite file
        sample_input: Optional sample input for inference test
    
    Returns:
        True if validation successful
    """
    print(f"\nValidating: {tflite_path}")
    
    # Load interpreter
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    
    # Get input/output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nInput details:")
    for detail in input_details:
        print(f"  Name: {detail['name']}")
        print(f"  Shape: {detail['shape']}")
        print(f"  Type: {detail['dtype']}")
    
    print("\nOutput details:")
    for detail in output_details:
        print(f"  Name: {detail['name']}")
        print(f"  Shape: {detail['shape']}")
        print(f"  Type: {detail['dtype']}")
    
    # Test inference
    if sample_input is not None:
        print("\nRunning test inference...")
        
        # Prepare input
        input_shape = input_details[0]['shape']
        input_dtype = input_details[0]['dtype']
        
        if len(sample_input.shape) == 1:
            sample_input = sample_input.reshape(1, -1)
        
        test_input = sample_input[:1].astype(input_dtype)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], test_input)
        interpreter.invoke()
        
        output = interpreter.get_tensor(output_details[0]['index'])
        predicted_class = np.argmax(output[0])
        confidence = output[0][predicted_class]
        
        print(f"  Predicted class: {predicted_class}")
        print(f"  Confidence: {confidence:.4f}")
        print("  Inference test: PASSED")
    
    return True

def create_labels_file(class_names_path: Path, output_path: Path):
    """
    Create labels.txt file for TFLite model.
    """
    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    
    # Arabic letter mapping (matching dataset folder names)
    arabic_mapping = {
        'ain': 'ع', 'al': 'ال', 'aleff': 'ا', 'bb': 'ب',
        'dal': 'د', 'dha': 'ظ', 'dhad': 'ض', 'fa': 'ف',
        'gaaf': 'ق', 'ghain': 'غ', 'ha': 'ه', 'haa': 'ح',
        'jeem': 'ج', 'kaaf': 'ك', 'khaa': 'خ', 'la': 'لا',
        'laam': 'ل', 'meem': 'م', 'nun': 'ن', 'ra': 'ر',
        'saad': 'ص', 'seen': 'س', 'sheen': 'ش', 'ta': 'ت',
        'taa': 'ط', 'thaa': 'ث', 'thal': 'ذ', 'toot': 'ة',
        'waw': 'و', 'ya': 'ي', 'yaa': 'ى', 'zay': 'ز',
    }
    
    labels = [arabic_mapping.get(name, name) for name in class_names]
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(labels))
    
    print(f"Labels file created: {output_path}")
    print(f"  Classes: {len(labels)}")
    return labels

def copy_to_flutter_assets(
    tflite_path: Path,
    labels_path: Path,
    flutter_assets_dir: Path
):
    """
    Copy model and labels to Flutter assets directory.
    """
    models_dir = flutter_assets_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy files
    shutil.copy(tflite_path, models_dir / "arsl_model.tflite")
    shutil.copy(labels_path, models_dir / "labels.txt")
    
    print(f"\nFiles copied to Flutter assets:")
    print(f"  {models_dir / 'arsl_model.tflite'}")
    print(f"  {models_dir / 'labels.txt'}")

def main():
    """Main export pipeline."""
    print("="*60)
    print("TensorFlow Lite Model Export")
    print("="*60)
    
    # Setup paths
    base_dir = Path(__file__).parent.parent
    models_dir = base_dir / "models"
    data_dir = base_dir / "data" / "processed"
    flutter_assets_dir = base_dir / "assets"
    
    # Find trained model
    model_name = CONFIG["model_name"]
    model_path = models_dir / f"{model_name}_best.keras"
    
    if not model_path.exists():
        model_path = models_dir / f"{model_name}_final.keras"
    
    if not model_path.exists():
        print(f"Error: No trained model found in {models_dir}")
        print("Please run train_model.py first.")
        
        # Create a dummy model for testing
        print("\nCreating dummy model for testing...")
        create_dummy_model(models_dir, model_name)
        model_path = models_dir / f"{model_name}_final.keras"
    
    # Load sample data for validation
    sample_data = None
    if (data_dir / "X_val.npy").exists():
        sample_data = np.load(data_dir / "X_val.npy")
    
    # Convert to TFLite
    output_path = models_dir / CONFIG["output_name"]
    success = convert_to_tflite(
        model_path,
        output_path,
        quantization=CONFIG["quantization"],
        representative_data=sample_data
    )
    
    if not success:
        print("Conversion failed!")
        return
    
    # Validate
    validate_tflite_model(output_path, sample_data)
    
    # Create labels file
    labels_path = models_dir / "labels.txt"
    if (data_dir / "class_names.json").exists():
        create_labels_file(data_dir / "class_names.json", labels_path)
    
    # Copy to Flutter assets
    copy_to_flutter_assets(output_path, labels_path, flutter_assets_dir)
    
    print("\n" + "="*60)
    print("Export complete!")
    print("="*60)
    print(f"\nModel ready for Flutter deployment:")
    print(f"  TFLite model: {output_path}")
    print(f"  Labels: {labels_path}")
    print(f"\nFlutter assets: {flutter_assets_dir / 'models'}")

def create_dummy_model(models_dir: Path, model_name: str):
    """Create a dummy model for testing the export pipeline."""
    from keras import layers
    
    models_dir.mkdir(parents=True, exist_ok=True)
    
    # Simple model matching the landmark architecture
    inputs = keras.Input(shape=(63,), name="landmark_input")
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(32, activation="softmax", name="predictions")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="ArSL_Landmark_Classifier")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    
    # Save
    model.save(models_dir / f"{model_name}_final.keras")
    print(f"Dummy model created: {models_dir / f'{model_name}_final.keras'}")

if __name__ == "__main__":
    main()
