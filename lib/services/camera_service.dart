import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

/// Service for managing camera access and frame capture.
/// 
/// Provides real-time camera frames for sign language recognition.
class CameraService extends ChangeNotifier {
  CameraController? _controller;
  List<CameraDescription>? _cameras;
  bool _isInitialized = false;
  bool _isProcessing = false;
  String? _errorMessage;

  // Frame processing callback
  Function(CameraImage)? _onFrame;

  /// Whether the camera is initialized and ready
  bool get isInitialized => _isInitialized;

  /// The camera controller
  CameraController? get controller => _controller;

  /// Any error message from initialization
  String? get errorMessage => _errorMessage;

  /// Whether we're currently processing a frame
  bool get isProcessing => _isProcessing;

  /// Available cameras
  List<CameraDescription>? get cameras => _cameras;

  /// Camera sensor orientation (for ML Kit rotation)
  int get sensorOrientation => _controller?.description.sensorOrientation ?? 0;

  /// Initialize the camera service
  Future<void> initialize({
    ResolutionPreset resolution = ResolutionPreset.medium,
    bool useFrontCamera = true,
  }) async {
    try {
      // Get available cameras
      _cameras = await availableCameras();
      
      if (_cameras == null || _cameras!.isEmpty) {
        _errorMessage = 'لا توجد كاميرا متاحة';
        notifyListeners();
        return;
      }

      // Select camera (front or back)
      CameraDescription selectedCamera = _cameras!.first;
      if (useFrontCamera) {
        selectedCamera = _cameras!.firstWhere(
          (camera) => camera.lensDirection == CameraLensDirection.front,
          orElse: () => _cameras!.first,
        );
      }

      // Create controller
      _controller = CameraController(
        selectedCamera,
        resolution,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420, // Required for hand_landmarker
      );

      // Initialize controller
      await _controller!.initialize();
      
      // Lock auto-focus for consistent detection
      await _controller!.setFocusMode(FocusMode.auto);
      
      _isInitialized = true;
      _errorMessage = null;
      notifyListeners();
      
    } catch (e) {
      _errorMessage = 'خطأ في تهيئة الكاميرا: $e';
      _isInitialized = false;
      notifyListeners();
      rethrow;
    }
  }

  /// Start streaming camera frames for processing
  Future<void> startImageStream(Function(CameraImage) onFrame) async {
    if (!_isInitialized || _controller == null) {
      throw StateError('Camera not initialized');
    }

    _onFrame = onFrame;
    debugPrint('Starting camera image stream...');
    
    await _controller!.startImageStream((CameraImage image) {
      // Skip if already processing to maintain frame rate
      if (_isProcessing) return;
      
      _isProcessing = true;
      
      try {
        _onFrame?.call(image);
      } finally {
        _isProcessing = false;
      }
    });
    debugPrint('Camera image stream started');
  }

  /// Stop streaming camera frames
  Future<void> stopImageStream() async {
    if (_controller != null && _controller!.value.isStreamingImages) {
      await _controller!.stopImageStream();
    }
    _onFrame = null;
    _isProcessing = false;
  }

  /// Switch between front and back camera
  Future<void> switchCamera() async {
    if (_cameras == null || _cameras!.length < 2) return;

    final currentLensDirection = _controller?.description.lensDirection;
    CameraDescription newCamera;

    if (currentLensDirection == CameraLensDirection.front) {
      newCamera = _cameras!.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.back,
        orElse: () => _cameras!.first,
      );
    } else {
      newCamera = _cameras!.firstWhere(
        (camera) => camera.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras!.first,
      );
    }

    // Stop current stream
    await stopImageStream();

    // Dispose current controller
    await _controller?.dispose();

    // Create new controller
    _controller = CameraController(
      newCamera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: ImageFormatGroup.yuv420,
    );

    await _controller!.initialize();
    _isInitialized = true;
    notifyListeners();
  }

  /// Pause the camera (for app lifecycle)
  Future<void> pause() async {
    await stopImageStream();
  }

  /// Resume the camera
  Future<void> resume() async {
    if (_onFrame != null) {
      await startImageStream(_onFrame!);
    }
  }

  /// Dispose of camera resources
  @override
  Future<void> dispose() async {
    await stopImageStream();
    await _controller?.dispose();
    _controller = null;
    _isInitialized = false;
    super.dispose();
  }
}

/// Extension to convert CameraImage to a format suitable for processing
extension CameraImageExtension on CameraImage {
  /// Get the image bytes in a processable format
  Uint8List get bytes {
    final WriteBuffer allBytes = WriteBuffer();
    for (final Plane plane in planes) {
      allBytes.putUint8List(plane.bytes);
    }
    return allBytes.done().buffer.asUint8List();
  }

  /// Get image dimensions
  int get imageWidth => width;
  int get imageHeight => height;
}
