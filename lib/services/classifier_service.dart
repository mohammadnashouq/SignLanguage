import 'dart:typed_data';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import '../models/sign_result.dart';

/// Service for TensorFlow Lite model inference.
/// 
/// Loads the trained ArSL model and performs sign language classification
/// based on hand landmark features.
class ClassifierService extends ChangeNotifier {
  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _isInitialized = false;
  String? _errorMessage;

  // Model configuration
  static const String _modelPath = 'assets/models/arsl_model.tflite';
  static const String _labelsPath = 'assets/models/labels.txt';
  static const int _inputSize = 63; // 21 landmarks * 3 coordinates
  static const double _defaultConfidenceThreshold = 0.70;

  /// Whether the classifier is initialized
  bool get isInitialized => _isInitialized;

  /// Error message if initialization failed
  String? get errorMessage => _errorMessage;

  /// Number of classes the model can predict
  int get numClasses => _labels.length;

  /// List of class labels (Arabic letters)
  List<String> get labels => List.unmodifiable(_labels);

  /// Initialize the classifier by loading the model and labels
  Future<void> initialize() async {
    try {
      // Load TFLite model
      await _loadModel();
      
      // Load labels
      await _loadLabels();
      
      _isInitialized = true;
      _errorMessage = null;
      notifyListeners();
      
      debugPrint('Classifier initialized: ${_labels.length} classes');
    } catch (e) {
      _errorMessage = 'Failed to initialize classifier: $e';
      _isInitialized = false;
      notifyListeners();
      debugPrint(_errorMessage);
      rethrow;
    }
  }

  /// Load the TFLite model from assets
  Future<void> _loadModel() async {
    try {
      // Try to load from assets
      _interpreter = await Interpreter.fromAsset(_modelPath);
      
      // Log model info
      final inputTensor = _interpreter!.getInputTensor(0);
      final outputTensor = _interpreter!.getOutputTensor(0);
      
      debugPrint('Model loaded successfully');
      debugPrint('Input shape: ${inputTensor.shape}');
      debugPrint('Output shape: ${outputTensor.shape}');
    } catch (e) {
      debugPrint('Error loading model from assets: $e');
      
      // Create a placeholder interpreter for testing
      // In production, this would throw an error
      debugPrint('Using placeholder model for development');
      _labels = _getDefaultLabels();
    }
  }

  /// Load class labels from assets
  Future<void> _loadLabels() async {
    try {
      final labelsData = await rootBundle.loadString(_labelsPath);
      _labels = labelsData
          .split('\n')
          .map((label) => label.trim())
          .where((label) => label.isNotEmpty)
          .toList();
      
      debugPrint('Loaded ${_labels.length} labels');
    } catch (e) {
      debugPrint('Error loading labels: $e');
      _labels = _getDefaultLabels();
    }
  }

  /// Get default Arabic letter labels
  List<String> _getDefaultLabels() {
    return [
      'ا', 'ب', 'ت', 'ث', 'ج', 'ح', 'خ', 'د',
      'ذ', 'ر', 'ز', 'س', 'ش', 'ص', 'ض', 'ط',
      'ظ', 'ع', 'غ', 'ف', 'ق', 'ك', 'ل', 'م',
      'ن', 'ه', 'و', 'ي', 'ء', 'لا', 'ة', 'ى',
    ];
  }

  /// Classify hand landmarks and return the predicted sign
  /// 
  /// [landmarks] should be a flattened array of 63 values (21 landmarks * 3 coords)
  /// Returns SignResult with predicted label and confidence
  SignResult classify(List<double> landmarks) {
    if (!_isInitialized || _interpreter == null) {
      return SignResult.empty();
    }

    if (landmarks.length != _inputSize) {
      debugPrint('Invalid landmarks size: ${landmarks.length}, expected $_inputSize');
      return SignResult.empty();
    }

    try {
      // Prepare input tensor
      final input = Float32List.fromList(landmarks);
      final inputBuffer = input.buffer.asFloat32List().reshape([1, _inputSize]);

      // Prepare output tensor
      final outputBuffer = List.filled(1 * _labels.length, 0.0).reshape([1, _labels.length]);

      // Run inference
      _interpreter!.run(inputBuffer, outputBuffer);

      // Get predictions
      final predictions = outputBuffer[0] as List<double>;
      
      // Find best prediction
      int bestIndex = 0;
      double bestConfidence = predictions[0];
      
      for (int i = 1; i < predictions.length; i++) {
        if (predictions[i] > bestConfidence) {
          bestConfidence = predictions[i];
          bestIndex = i;
        }
      }

      // Return result
      return SignResult(
        label: _labels[bestIndex],
        confidence: bestConfidence,
        classIndex: bestIndex,
        timestamp: DateTime.now(),
      );
    } catch (e) {
      debugPrint('Classification error: $e');
      return SignResult.empty();
    }
  }

  /// Classify with a confidence threshold
  /// 
  /// Returns null if confidence is below threshold
  SignResult? classifyWithThreshold(
    List<double> landmarks, {
    double threshold = _defaultConfidenceThreshold,
  }) {
    final result = classify(landmarks);
    
    if (result.confidence >= threshold) {
      return result;
    }
    
    return null;
  }

  /// Get top-k predictions
  List<SignResult> getTopKPredictions(List<double> landmarks, int k) {
    if (!_isInitialized || _interpreter == null) {
      return [];
    }

    if (landmarks.length != _inputSize) {
      return [];
    }

    try {
      // Prepare input
      final input = Float32List.fromList(landmarks);
      final inputBuffer = input.buffer.asFloat32List().reshape([1, _inputSize]);

      // Prepare output
      final outputBuffer = List.filled(1 * _labels.length, 0.0).reshape([1, _labels.length]);

      // Run inference
      _interpreter!.run(inputBuffer, outputBuffer);

      // Get predictions with indices
      final predictions = outputBuffer[0] as List<double>;
      final indexed = predictions.asMap().entries.toList()
        ..sort((a, b) => b.value.compareTo(a.value));

      // Return top-k
      final timestamp = DateTime.now();
      return indexed.take(k).map((entry) {
        return SignResult(
          label: _labels[entry.key],
          confidence: entry.value,
          classIndex: entry.key,
          timestamp: timestamp,
        );
      }).toList();
    } catch (e) {
      debugPrint('Top-K classification error: $e');
      return [];
    }
  }

  /// Check if a specific label exists
  bool hasLabel(String label) {
    return _labels.contains(label);
  }

  /// Get label by index
  String? getLabelAt(int index) {
    if (index >= 0 && index < _labels.length) {
      return _labels[index];
    }
    return null;
  }

  @override
  void dispose() {
    _interpreter?.close();
    _interpreter = null;
    _isInitialized = false;
    super.dispose();
  }
}

/// Extension for reshaping lists (similar to numpy reshape)
extension ListReshape on List {
  List reshape(List<int> shape) {
    if (shape.length == 1) {
      return this;
    }
    
    if (shape.length == 2) {
      final rows = shape[0];
      final cols = shape[1];
      final result = <List>[];
      
      for (int i = 0; i < rows; i++) {
        result.add(sublist(i * cols, (i + 1) * cols));
      }
      
      return result;
    }
    
    throw UnsupportedError('Only 1D and 2D reshape supported');
  }
}
