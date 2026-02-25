# مترجم لغة الإشارة العربية
# Arabic Sign Language Translator

An offline Android application that translates Arabic Sign Language (ArSL) to text using the device camera in real-time.

## Features

- **Real-time Translation**: Uses device camera to detect and translate sign language gestures
- **Offline Support**: All processing happens on-device, no internet required
- **Arabic Support**: Full RTL support for Arabic text display
- **Stability-based Deduplication**: Intelligent frame-to-letter conversion with state machine
- **Modern UI**: Clean, accessible interface with visual feedback

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     Flutter Android App                      │
├─────────────────────────────────────────────────────────────┤
│  Camera Feed → MediaPipe Hands → TFLite Model → Deduplication → Text Display │
└─────────────────────────────────────────────────────────────┘
```

### Components

1. **Camera Service**: Real-time frame capture from device camera
2. **MediaPipe Service**: Hand landmark detection (21 landmarks × 3 coordinates)
3. **Classifier Service**: TensorFlow Lite model inference
4. **Deduplication Service**: Stability-based state machine for letter emission

## Project Structure

```
SignLanguage/
├── lib/                        # Flutter Dart source code
│   ├── main.dart              # App entry point
│   ├── screens/
│   │   └── camera_screen.dart # Main camera view
│   ├── services/
│   │   ├── camera_service.dart
│   │   ├── mediapipe_service.dart
│   │   ├── classifier_service.dart
│   │   └── deduplication_service.dart
│   ├── models/
│   │   ├── sign_result.dart
│   │   └── recognition_state.dart
│   └── widgets/
│       └── text_display.dart
├── assets/models/              # ML models
│   ├── arsl_model.tflite
│   └── labels.txt
├── ml_training/               # Python training scripts
│   ├── requirements.txt
│   ├── download_dataset.py
│   ├── data_preprocessing.py
│   ├── train_model.py
│   └── export_tflite.py
└── android/                   # Android configuration
```

## Getting Started

### Prerequisites

- Flutter SDK 3.0+
- Android Studio / VS Code
- Android device with camera (API 24+)
- Python 3.9+ (for training)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd SignLanguage
   ```

2. **Install Flutter dependencies**
   ```bash
   flutter pub get
   ```

3. **Run the app**
   ```bash
   flutter run
   ```

### Training Your Own Model

1. **Set up Python environment**
   ```bash
   cd ml_training
   pip install -r requirements.txt
   ```

2. **Download dataset**
   ```bash
   python download_dataset.py
   ```

3. **Preprocess data**
   ```bash
   python data_preprocessing.py
   ```

4. **Train model**
   ```bash
   python train_model.py
   ```

5. **Export to TFLite**
   ```bash
   python export_tflite.py
   ```

## Deduplication System

The app uses a stability-based state machine to handle the many-frames-to-one-letter problem:

```
IDLE → SIGNING → STABLE → COOLDOWN → IDLE
```

- **IDLE**: No hand detected or neutral pose
- **SIGNING**: Accumulating predictions, tracking stability
- **STABLE**: Same prediction for N frames, letter emitted
- **COOLDOWN**: Waiting for transition (neutral pose or different sign)

### Configuration

```dart
DeduplicationConfig(
  stabilityThreshold: 18,      // Frames for stability (~0.6s at 30fps)
  confidenceThreshold: 0.70,   // Min prediction confidence
  neutralPoseThreshold: 0.50,  // Below this = neutral
)
```

## Supported Signs

The app supports 32 Arabic letter signs:
ا ب ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ ف ق ك ل م ن ه و ي ء لا ة ى

## Datasets

Recommended datasets for training:
- **ArSL2018**: 54,049 images, 32 Arabic letters (Kaggle)
- **Arabic Alphabets Sign Language Dataset (AASL)**: RGB images (Kaggle)
- **KArSL**: Kinect Arabic Sign Language for words (Academic)

## Tech Stack

- **Flutter**: Cross-platform UI framework
- **TensorFlow Lite**: On-device ML inference
- **MediaPipe**: Hand landmark detection
- **Provider**: State management
- **Camera**: Real-time frame capture

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting PRs.

## Acknowledgments

- Google MediaPipe team for hand detection
- TensorFlow team for TFLite
- Arabic Sign Language research community
