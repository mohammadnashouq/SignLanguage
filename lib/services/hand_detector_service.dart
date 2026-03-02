import 'dart:math';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:hand_landmarker/hand_landmarker.dart';

/// Service for detecting hands and extracting landmarks from camera frames.
/// 
/// Uses MediaPipe Hand Landmarker for proper 21-point hand landmark detection
/// required for sign language classification.
class HandDetectorService extends ChangeNotifier {
  HandLandmarkerPlugin? _handLandmarker;
  bool _isInitialized = false;
  bool _isProcessing = false;
  List<double>? _lastLandmarks;
  List<Hand>? _lastHands;
  
  bool get isInitialized => _isInitialized;
  bool get isProcessing => _isProcessing;
  List<double>? get lastLandmarks => _lastLandmarks;
  bool get hasHand => _lastLandmarks != null;
  List<Hand>? get lastHands => _lastHands;

  /// Initialize the hand detector
  Future<void> initialize() async {
    try {
      debugPrint('Initializing HandLandmarkerPlugin...');
      
      // Initialize the hand landmarker with GPU acceleration
      _handLandmarker = HandLandmarkerPlugin.create(
        numHands: 1,  // Only detect one hand for sign language
        minHandDetectionConfidence: 0.3,  // Lower threshold for better detection
        delegate: HandLandmarkerDelegate.gpu,
      );
      
      _isInitialized = true;
      debugPrint('HandDetectorService initialized with MediaPipe Hand Landmarker');
      notifyListeners();
    } catch (e) {
      debugPrint('HandDetectorService initialization error: $e');
      // Try with CPU if GPU fails
      try {
        debugPrint('Trying CPU delegate...');
        _handLandmarker = HandLandmarkerPlugin.create(
          numHands: 1,
          minHandDetectionConfidence: 0.3,
          delegate: HandLandmarkerDelegate.cpu,
        );
        _isInitialized = true;
        debugPrint('HandDetectorService initialized with CPU delegate');
      } catch (e2) {
        debugPrint('CPU initialization also failed: $e2');
        _isInitialized = false;
        rethrow;
      }
      notifyListeners();
    }
  }

  /// Process a camera frame and extract hand landmarks
  Future<List<double>?> processFrame(CameraImage image, int rotation) async {
    if (!_isInitialized || _isProcessing || _handLandmarker == null) {
      return _lastLandmarks;
    }

    _isProcessing = true;

    try {
      // Check image format - hand_landmarker requires YUV with 3 planes
      if (image.planes.length < 3) {
        debugPrint('Image format not supported: ${image.planes.length} planes');
        _isProcessing = false;
        return null;
      }
      
      // Detect hands in the image
      final hands = _handLandmarker!.detect(image, rotation);
      
      _lastHands = hands;
      
      if (hands.isEmpty) {
        _lastLandmarks = null;
        _isProcessing = false;
        notifyListeners();
        return null;
      }
      
      // Get the first detected hand
      final hand = hands.first;
      final landmarks = hand.landmarks;
      
      debugPrint('Hand detected with ${landmarks.length} landmarks');
      
      if (landmarks.length != 21) {
        debugPrint('Invalid landmark count: ${landmarks.length}');
        _lastLandmarks = null;
        _isProcessing = false;
        return null;
      }
      
      // Convert to flat array (21 landmarks * 3 coordinates = 63 values)
      final flatLandmarks = _normalizeLandmarks(landmarks);
      
      _lastLandmarks = flatLandmarks;
      _isProcessing = false;
      notifyListeners();
      
      return flatLandmarks;
    } catch (e) {
      debugPrint('Frame processing error: $e');
      _isProcessing = false;
      return null;
    }
  }

  /// Normalize landmarks to be centered and scaled
  /// 
  /// Uses the same normalization as training:
  /// 1. Subtract wrist position (landmark 0)
  /// 2. Scale by distance to middle finger MCP (landmark 9)
  List<double> _normalizeLandmarks(List<Landmark> landmarks) {
    // Extract raw coordinates
    final List<double> rawX = [];
    final List<double> rawY = [];
    final List<double> rawZ = [];
    
    for (final landmark in landmarks) {
      rawX.add(landmark.x);
      rawY.add(landmark.y);
      rawZ.add(landmark.z);
    }
    
    // Get wrist position (landmark 0) as reference
    final wristX = rawX[0];
    final wristY = rawY[0];
    final wristZ = rawZ[0];
    
    // Calculate centered coordinates
    final List<double> centeredX = rawX.map((x) => x - wristX).toList();
    final List<double> centeredY = rawY.map((y) => y - wristY).toList();
    final List<double> centeredZ = rawZ.map((z) => z - wristZ).toList();
    
    // Scale by distance to middle finger MCP (landmark 9) - same as training
    // This is the distance from wrist to middle finger MCP
    final double middleMcpX = centeredX[9];
    final double middleMcpY = centeredY[9];
    final double middleMcpZ = centeredZ[9];
    
    double scale = sqrt(middleMcpX * middleMcpX + middleMcpY * middleMcpY + middleMcpZ * middleMcpZ);
    if (scale < 0.001) scale = 1.0;
    
    // Normalize landmarks
    final List<double> normalized = [];
    for (int i = 0; i < 21; i++) {
      normalized.add(centeredX[i] / scale);
      normalized.add(centeredY[i] / scale);
      normalized.add(centeredZ[i] / scale);
    }
    
    return normalized;
  }

  @override
  void dispose() {
    _handLandmarker?.dispose();
    _handLandmarker = null;
    _isInitialized = false;
    super.dispose();
  }
}
