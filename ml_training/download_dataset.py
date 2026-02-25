"""
Arabic Sign Language Dataset Downloader

Downloads the ArSL2018 dataset from Kaggle for training.
Requires Kaggle API credentials to be set up.

Dataset: ArSL2018 - Arabic Sign Language Alphabet
- 54,049 images
- 32 Arabic letter classes
- 64x64 grayscale images
"""

import os
import sys
import zipfile
import shutil
from pathlib import Path

# Dataset configurations
DATASETS = {
    "arsl2018": {
        "kaggle_id": "grassknoted/asl-alphabet",  # Placeholder - replace with actual ArSL dataset
        "description": "Arabic Sign Language Alphabet (32 classes)",
        "url": "https://www.kaggle.com/datasets/ammarsayedtaha/arabic-sign-language-dataset-2022"
    },
    "arsl_letters": {
        "kaggle_id": "ammarsayedtaha/arabic-sign-language-dataset-2022",
        "description": "Arabic Sign Language Letters Dataset",
        "url": "https://www.kaggle.com/datasets/ammarsayedtaha/arabic-sign-language-dataset-2022"
    }
}

def setup_data_directory():
    """Create the data directory structure."""
    base_dir = Path(__file__).parent.parent / "data"
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Data directories created at: {base_dir}")
    return base_dir, raw_dir, processed_dir

def check_kaggle_credentials():
    """Check if Kaggle API credentials are configured."""
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_json = kaggle_dir / "kaggle.json"
    
    if not kaggle_json.exists():
        print("\n" + "="*60)
        print("KAGGLE API SETUP REQUIRED")
        print("="*60)
        print("""
To download datasets from Kaggle, you need to set up API credentials:

1. Go to https://www.kaggle.com/settings
2. Click 'Create New Token' under the API section
3. This downloads a kaggle.json file
4. Move it to: ~/.kaggle/kaggle.json (or %USERPROFILE%\\.kaggle\\kaggle.json on Windows)
5. Run this script again

Alternatively, you can manually download the dataset from:
""")
        for name, info in DATASETS.items():
            print(f"  - {info['description']}: {info['url']}")
        print("\nPlace the extracted files in the 'data/raw' directory.")
        print("="*60 + "\n")
        return False
    return True

def download_dataset_kaggle(dataset_id: str, output_dir: Path):
    """Download dataset using Kaggle API."""
    try:
        import kaggle
        print(f"Downloading {dataset_id}...")
        kaggle.api.dataset_download_files(dataset_id, path=str(output_dir), unzip=True)
        print(f"Dataset downloaded to: {output_dir}")
        return True
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False

def create_sample_dataset():
    """
    Create a sample dataset structure for testing when real dataset isn't available.
    This helps test the training pipeline without requiring the full dataset.
    """
    base_dir, raw_dir, processed_dir = setup_data_directory()
    sample_dir = raw_dir / "sample"
    
    # Arabic letters (32 classes in ArSL)
    arabic_letters = [
        'alef', 'ba', 'ta', 'tha', 'jeem', 'hha', 'kha', 'dal', 'thal', 'ra',
        'zay', 'seen', 'sheen', 'sad', 'dad', 'taa', 'dhaa', 'ain', 'ghain', 'fa',
        'qaf', 'kaf', 'lam', 'meem', 'noon', 'ha', 'waw', 'ya', 'hamza', 
        'lam_alef', 'taa_marbuta', 'alef_maqsura'
    ]
    
    print(f"\nCreating sample dataset structure with {len(arabic_letters)} classes...")
    
    # Create directories for each class
    for letter in arabic_letters:
        letter_dir = sample_dir / letter
        letter_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a placeholder file
        placeholder = letter_dir / "placeholder.txt"
        placeholder.write_text(f"Place {letter} sign language images here.\n"
                              f"Expected format: JPG/PNG images of hand signs.\n"
                              f"Recommended: 224x224 or 64x64 resolution.")
    
    print(f"Sample structure created at: {sample_dir}")
    print(f"\nClasses created: {len(arabic_letters)}")
    print("\nTo use the training pipeline:")
    print("1. Download the ArSL dataset from Kaggle")
    print("2. Extract images into the corresponding class folders")
    print("3. Run data_preprocessing.py to process the images")
    
    # Create labels file
    labels_file = processed_dir / "labels.txt"
    labels_file.write_text("\n".join(arabic_letters))
    print(f"\nLabels file created: {labels_file}")
    
    return arabic_letters

def main():
    print("="*60)
    print("Arabic Sign Language Dataset Setup")
    print("="*60)
    
    base_dir, raw_dir, processed_dir = setup_data_directory()
    
    # Check for existing data
    existing_files = list(raw_dir.glob("*"))
    if existing_files:
        print(f"\nExisting files found in {raw_dir}:")
        for f in existing_files[:10]:
            print(f"  - {f.name}")
        if len(existing_files) > 10:
            print(f"  ... and {len(existing_files) - 10} more")
    
    # Try to download from Kaggle
    if check_kaggle_credentials():
        print("\nKaggle credentials found!")
        print("\nAvailable datasets:")
        for i, (name, info) in enumerate(DATASETS.items(), 1):
            print(f"  {i}. {info['description']}")
        
        choice = input("\nEnter dataset number to download (or 's' for sample structure): ").strip()
        
        if choice.lower() == 's':
            create_sample_dataset()
        else:
            try:
                idx = int(choice) - 1
                dataset_key = list(DATASETS.keys())[idx]
                dataset_info = DATASETS[dataset_key]
                download_dataset_kaggle(dataset_info["kaggle_id"], raw_dir)
            except (ValueError, IndexError):
                print("Invalid choice. Creating sample structure instead.")
                create_sample_dataset()
    else:
        print("\nCreating sample dataset structure for testing...")
        create_sample_dataset()
    
    print("\n" + "="*60)
    print("Setup complete!")
    print("="*60)

if __name__ == "__main__":
    main()
