import 'dart:collection';
import 'package:flutter/foundation.dart';
import '../models/sign_result.dart';
import '../models/recognition_state.dart';

/// Service for stability-based deduplication of sign language predictions.
/// 
/// This service implements a state machine that:
/// 1. Accumulates predictions in a buffer
/// 2. Detects stability (same prediction for N frames)
/// 3. Emits letters only when stable
/// 4. Waits for transition (neutral pose or different sign) before next emission
/// 
/// State Machine:
/// IDLE → SIGNING → STABLE → COOLDOWN → IDLE
class DeduplicationService extends ChangeNotifier {
  // Configuration
  DeduplicationConfig _config;
  
  // Current state
  RecognitionState _state = RecognitionState.idle;
  
  // Prediction buffer (ring buffer)
  final Queue<PredictionEntry> _predictionBuffer = Queue();
  
  // Tracking variables
  String? _lastEmittedLabel;
  int _stabilityCounter = 0;
  int _cooldownCounter = 0;
  String? _currentCandidate;
  
  // Accumulated text output
  final StringBuffer _accumulatedText = StringBuffer();
  
  // Callbacks
  Function(String)? onLetterEmitted;

  DeduplicationService({DeduplicationConfig? config})
      : _config = config ?? DeduplicationConfig.defaultConfig;

  /// Current recognition state
  RecognitionState get state => _state;

  /// Current configuration
  DeduplicationConfig get config => _config;

  /// Accumulated recognized text
  String get accumulatedText => _accumulatedText.toString();

  /// Last emitted label
  String? get lastEmittedLabel => _lastEmittedLabel;

  /// Current stability progress (0.0 to 1.0)
  double get stabilityProgress {
    if (_state != RecognitionState.signing) return 0.0;
    return (_stabilityCounter / _config.stabilityThreshold).clamp(0.0, 1.0);
  }

  /// Current candidate being tracked
  String? get currentCandidate => _currentCandidate;

  /// Update configuration
  void updateConfig(DeduplicationConfig newConfig) {
    _config = newConfig;
    notifyListeners();
  }

  /// Process a new prediction from the classifier
  /// 
  /// Returns the emitted letter if one is produced, null otherwise.
  String? processPrediction(SignResult? result) {
    // Handle null/invalid predictions
    if (result == null || result.isEmpty) {
      return _handleNoDetection();
    }

    // Check confidence threshold
    if (result.confidence < _config.confidenceThreshold) {
      return _handleLowConfidence(result);
    }

    // Add to buffer
    _addToBuffer(PredictionEntry(
      label: result.label,
      confidence: result.confidence,
      classIndex: result.classIndex,
      timestamp: result.timestamp,
    ));

    // Process based on current state
    switch (_state) {
      case RecognitionState.idle:
        return _processInIdle(result);
      case RecognitionState.signing:
        return _processInSigning(result);
      case RecognitionState.stable:
        return _processInStable(result);
      case RecognitionState.cooldown:
        return _processInCooldown(result);
    }
  }

  /// Handle no hand detection
  String? _handleNoDetection() {
    // Add empty prediction to buffer
    _addToBuffer(PredictionEntry.empty());

    // Reset based on state
    if (_state == RecognitionState.signing) {
      // Lost hand while signing - reset
      _resetTracking();
      _setState(RecognitionState.idle);
    } else if (_state == RecognitionState.cooldown) {
      // No hand in cooldown - transition to idle
      _cooldownCounter = 0;
      _setState(RecognitionState.idle);
    }

    return null;
  }

  /// Handle low confidence prediction
  String? _handleLowConfidence(SignResult result) {
    // Treat as neutral pose if confidence is very low
    if (result.confidence < _config.neutralPoseThreshold) {
      return _handleNoDetection();
    }

    // For medium confidence, just don't count towards stability
    if (_state == RecognitionState.cooldown) {
      _cooldownCounter++;
      if (_cooldownCounter >= _config.cooldownFrames) {
        _setState(RecognitionState.idle);
      }
    }

    return null;
  }

  /// Process prediction in IDLE state
  String? _processInIdle(SignResult result) {
    // Hand detected with valid prediction - start signing
    _currentCandidate = result.label;
    _stabilityCounter = 1;
    _setState(RecognitionState.signing);
    return null;
  }

  /// Process prediction in SIGNING state
  String? _processInSigning(SignResult result) {
    // Check if same prediction as current candidate
    if (result.label == _currentCandidate) {
      _stabilityCounter++;

      // Check for stability threshold
      if (_stabilityCounter >= _config.stabilityThreshold) {
        _setState(RecognitionState.stable);
        return _emitLetter(result.label);
      }
    } else {
      // Different prediction - reset counter with new candidate
      _currentCandidate = result.label;
      _stabilityCounter = 1;
    }

    return null;
  }

  /// Process prediction in STABLE state
  String? _processInStable(SignResult result) {
    // Immediately transition to cooldown after emission
    _cooldownCounter = 0;
    _setState(RecognitionState.cooldown);
    return null;
  }

  /// Process prediction in COOLDOWN state
  String? _processInCooldown(SignResult result) {
    // Check for transition conditions
    
    // 1. Different sign detected - start new signing
    if (result.label != _lastEmittedLabel) {
      _currentCandidate = result.label;
      _stabilityCounter = 1;
      _setState(RecognitionState.signing);
      return null;
    }

    // 2. Same sign continues - increment cooldown
    _cooldownCounter++;

    // 3. After cooldown frames, if still same sign, allow re-detection
    // This handles repeated letters like "لل"
    if (_cooldownCounter >= _config.cooldownFrames * 3) {
      _currentCandidate = result.label;
      _stabilityCounter = 1;
      _setState(RecognitionState.signing);
    }

    return null;
  }

  /// Emit a letter and update accumulated text
  String _emitLetter(String label) {
    _lastEmittedLabel = label;
    _accumulatedText.write(label);
    
    debugPrint('Letter emitted: $label');
    
    // Call callback if set
    onLetterEmitted?.call(label);
    
    notifyListeners();
    return label;
  }

  /// Add entry to ring buffer
  void _addToBuffer(PredictionEntry entry) {
    _predictionBuffer.add(entry);
    
    // Maintain buffer size
    while (_predictionBuffer.length > _config.bufferSize) {
      _predictionBuffer.removeFirst();
    }
  }

  /// Set new state
  void _setState(RecognitionState newState) {
    if (_state != newState) {
      debugPrint('State: ${_state.englishName} → ${newState.englishName}');
      _state = newState;
      notifyListeners();
    }
  }

  /// Reset tracking variables
  void _resetTracking() {
    _currentCandidate = null;
    _stabilityCounter = 0;
    _cooldownCounter = 0;
  }

  /// Clear accumulated text
  void clearText() {
    _accumulatedText.clear();
    notifyListeners();
  }

  /// Delete last character from accumulated text
  void deleteLastCharacter() {
    final currentText = _accumulatedText.toString();
    if (currentText.isNotEmpty) {
      _accumulatedText.clear();
      _accumulatedText.write(currentText.substring(0, currentText.length - 1));
      notifyListeners();
    }
  }

  /// Add a space to accumulated text
  void addSpace() {
    _accumulatedText.write(' ');
    notifyListeners();
  }

  /// Reset the entire service state
  void reset() {
    _state = RecognitionState.idle;
    _predictionBuffer.clear();
    _resetTracking();
    _lastEmittedLabel = null;
    _accumulatedText.clear();
    notifyListeners();
  }

  /// Get buffer statistics for debugging
  Map<String, dynamic> getBufferStats() {
    if (_predictionBuffer.isEmpty) {
      return {'empty': true};
    }

    final labelCounts = <String, int>{};
    for (final entry in _predictionBuffer) {
      if (!entry.isEmpty) {
        labelCounts[entry.label] = (labelCounts[entry.label] ?? 0) + 1;
      }
    }

    return {
      'bufferSize': _predictionBuffer.length,
      'labelCounts': labelCounts,
      'stabilityCounter': _stabilityCounter,
      'currentCandidate': _currentCandidate,
    };
  }

  /// Check if neutral pose is detected based on recent predictions
  bool isNeutralPoseDetected() {
    if (_predictionBuffer.length < 3) return false;

    // Check last few predictions for low confidence
    final recentPredictions = _predictionBuffer.toList().reversed.take(3);
    return recentPredictions.every((p) => 
      p.isEmpty || p.confidence < _config.neutralPoseThreshold
    );
  }

  @override
  void dispose() {
    _predictionBuffer.clear();
    super.dispose();
  }
}
