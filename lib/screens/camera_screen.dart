import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import 'package:provider/provider.dart';
import '../services/camera_service.dart';
import '../services/classifier_service.dart';
import '../services/deduplication_service.dart';
import '../services/hand_detector_service.dart';
import '../widgets/text_display.dart';
import '../models/sign_result.dart';
import '../models/recognition_state.dart';

/// Main camera screen for sign language recognition.
/// 
/// Displays camera preview with real-time sign language translation
/// and text output display.
class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen>
    with WidgetsBindingObserver {
  // Services
  late CameraService _cameraService;
  late HandDetectorService _handDetector;
  
  // State
  bool _isInitializing = true;
  String? _errorMessage;
  SignResult? _lastResult;
  bool _isProcessingFrame = false;
  int _cameraRotation = 0;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    _cameraService = CameraService();
    _handDetector = HandDetectorService();
    _initializeCamera();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    // Handle app lifecycle changes
    if (state == AppLifecycleState.inactive) {
      _cameraService.pause();
    } else if (state == AppLifecycleState.resumed) {
      _cameraService.resume();
    }
  }

  Future<void> _initializeCamera() async {
    try {
      debugPrint('Starting camera initialization...');
      setState(() {
        _isInitializing = true;
        _errorMessage = null;
      });

      // Initialize camera
      debugPrint('Initializing camera service...');
      await _cameraService.initialize(
        resolution: ResolutionPreset.medium,
        useFrontCamera: true,
      );
      debugPrint('Camera service initialized');

      // Get camera rotation for ML Kit
      _cameraRotation = _cameraService.sensorOrientation;
      debugPrint('Camera rotation: $_cameraRotation');

      // Initialize hand detector
      debugPrint('Initializing hand detector...');
      await _handDetector.initialize();
      debugPrint('Hand detector initialized');

      // Start frame processing
      debugPrint('Starting frame processing...');
      await _startFrameProcessing();
      debugPrint('Frame processing started');

      setState(() {
        _isInitializing = false;
      });
      debugPrint('Camera initialization complete');
    } catch (e) {
      debugPrint('Camera initialization error: $e');
      setState(() {
        _isInitializing = false;
        _errorMessage = 'خطأ في تهيئة الكاميرا: $e';
      });
    }
  }

  Future<void> _startFrameProcessing() async {
    debugPrint('Starting frame processing...');
    await _cameraService.startImageStream((CameraImage image) async {
      if (_isProcessingFrame) return;
      _isProcessingFrame = true;

      try {
        debugPrint('Processing frame: ${image.width}x${image.height}');
        // Process frame for hand landmarks using pose detection
        final landmarks = await _handDetector.processFrame(image, _cameraRotation);
        
        if (landmarks != null && landmarks.length == 63) {
          // Classify the sign using the landmarks
          if (mounted) {
            final classifier = context.read<ClassifierService>();
            final result = classifier.classifyWithThreshold(landmarks);
            
            // Process through deduplication
            final deduplication = context.read<DeduplicationService>();
            deduplication.processPrediction(result);
            
            if (mounted) {
              setState(() {
                _lastResult = result;
              });
            }
          }
        } else {
          // No hand detected
          if (mounted) {
            final deduplication = context.read<DeduplicationService>();
            deduplication.processPrediction(null);
            
            setState(() {
              _lastResult = null;
            });
          }
        }
      } catch (e) {
        debugPrint('Frame processing error: $e');
      } finally {
        _isProcessingFrame = false;
      }
    });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    _cameraService.dispose();
    _handDetector.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      extendBodyBehindAppBar: true,
      appBar: _buildAppBar(),
      body: _buildBody(),
    );
  }

  PreferredSizeWidget _buildAppBar() {
    return AppBar(
      backgroundColor: Colors.transparent,
      elevation: 0,
      title: const Text(
        'مترجم لغة الإشارة',
        style: TextStyle(
          fontWeight: FontWeight.bold,
          fontSize: 20,
        ),
      ),
      actions: [
        // Settings button
        IconButton(
          icon: const Icon(Icons.settings_rounded),
          onPressed: _showSettings,
        ),
        // Camera switch button
        IconButton(
          icon: const Icon(Icons.cameraswitch_rounded),
          onPressed: () async {
            await _cameraService.switchCamera();
            setState(() {});
          },
        ),
      ],
    );
  }

  Widget _buildBody() {
    if (_isInitializing) {
      return _buildLoadingView();
    }

    if (_errorMessage != null) {
      return _buildErrorView();
    }

    return Stack(
      children: [
        // Camera preview
        _buildCameraPreview(),
        
        // Gradient overlay
        _buildGradientOverlay(),
        
        // Recognition overlay
        _buildRecognitionOverlay(),
        
        // Text display at bottom
        _buildTextDisplay(),
        
        // Debug info (development only)
        if (false) _buildDebugInfo(), // Set to true to show debug info
      ],
    );
  }

  Widget _buildLoadingView() {
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF0D1117), Color(0xFF161B22)],
        ),
      ),
      child: const Center(
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            CircularProgressIndicator(
              valueColor: AlwaysStoppedAnimation<Color>(Color(0xFF1E88E5)),
            ),
            SizedBox(height: 24),
            Text(
              'جاري تهيئة الكاميرا...',
              style: TextStyle(
                color: Colors.white70,
                fontSize: 16,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildErrorView() {
    return Container(
      decoration: const BoxDecoration(
        gradient: LinearGradient(
          begin: Alignment.topCenter,
          end: Alignment.bottomCenter,
          colors: [Color(0xFF0D1117), Color(0xFF161B22)],
        ),
      ),
      child: Center(
        child: Padding(
          padding: const EdgeInsets.all(32),
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const Icon(
                Icons.error_outline_rounded,
                size: 64,
                color: Colors.redAccent,
              ),
              const SizedBox(height: 24),
              Text(
                _errorMessage!,
                style: const TextStyle(
                  color: Colors.white70,
                  fontSize: 16,
                ),
                textAlign: TextAlign.center,
              ),
              const SizedBox(height: 32),
              ElevatedButton.icon(
                onPressed: _initializeCamera,
                icon: const Icon(Icons.refresh_rounded),
                label: const Text('إعادة المحاولة'),
                style: ElevatedButton.styleFrom(
                  backgroundColor: const Color(0xFF1E88E5),
                  foregroundColor: Colors.white,
                  padding: const EdgeInsets.symmetric(
                    horizontal: 32,
                    vertical: 16,
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }

  Widget _buildCameraPreview() {
    if (!_cameraService.isInitialized || _cameraService.controller == null) {
      return Container(color: Colors.black);
    }

    return SizedBox.expand(
      child: FittedBox(
        fit: BoxFit.cover,
        child: SizedBox(
          width: _cameraService.controller!.value.previewSize?.height ?? 0,
          height: _cameraService.controller!.value.previewSize?.width ?? 0,
          child: CameraPreview(_cameraService.controller!),
        ),
      ),
    );
  }

  Widget _buildGradientOverlay() {
    return Positioned.fill(
      child: IgnorePointer(
        child: Container(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              begin: Alignment.topCenter,
              end: Alignment.bottomCenter,
              colors: [
                Colors.black.withOpacity(0.5),
                Colors.transparent,
                Colors.transparent,
                Colors.black.withOpacity(0.7),
              ],
              stops: const [0.0, 0.2, 0.6, 1.0],
            ),
          ),
        ),
      ),
    );
  }

  Widget _buildRecognitionOverlay() {
    return Consumer<DeduplicationService>(
      builder: (context, deduplication, child) {
        final state = deduplication.state;
        final candidate = deduplication.currentCandidate;
        final progress = deduplication.stabilityProgress;

        return Positioned(
          top: MediaQuery.of(context).padding.top + 80,
          left: 0,
          right: 0,
          child: Center(
            child: AnimatedSwitcher(
              duration: const Duration(milliseconds: 200),
              child: candidate != null
                  ? _buildRecognitionBubble(candidate, progress)
                  : const SizedBox.shrink(),
            ),
          ),
        );
      },
    );
  }

  Widget _buildRecognitionBubble(String candidate, double progress) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 16),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.6),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: Color.lerp(
            Colors.blue.withOpacity(0.5),
            Colors.green,
            progress,
          )!,
          width: 2,
        ),
        boxShadow: [
          BoxShadow(
            color: Color.lerp(
              Colors.blue.withOpacity(0.3),
              Colors.green.withOpacity(0.3),
              progress,
            )!,
            blurRadius: 15,
            spreadRadius: 2,
          ),
        ],
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            candidate,
            style: const TextStyle(
              color: Colors.white,
              fontSize: 48,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(height: 8),
          SizedBox(
            width: 100,
            height: 4,
            child: LinearProgressIndicator(
              value: progress,
              backgroundColor: Colors.white.withOpacity(0.2),
              valueColor: AlwaysStoppedAnimation(
                Color.lerp(Colors.blue, Colors.green, progress),
              ),
              borderRadius: BorderRadius.circular(2),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildTextDisplay() {
    return Positioned(
      left: 0,
      right: 0,
      bottom: 0,
      child: SafeArea(
        child: Consumer<DeduplicationService>(
          builder: (context, deduplication, child) {
            return TextDisplayWidget(
              text: deduplication.accumulatedText,
              state: deduplication.state,
              stabilityProgress: deduplication.stabilityProgress,
              currentCandidate: deduplication.currentCandidate,
              onClear: deduplication.clearText,
              onBackspace: deduplication.deleteLastCharacter,
              onSpace: deduplication.addSpace,
            );
          },
        ),
      ),
    );
  }

  Widget _buildDebugInfo() {
    return Positioned(
      top: MediaQuery.of(context).padding.top + 60,
      right: 16,
      child: Container(
        padding: const EdgeInsets.all(8),
        decoration: BoxDecoration(
          color: Colors.black.withOpacity(0.7),
          borderRadius: BorderRadius.circular(8),
        ),
        child: Consumer<DeduplicationService>(
          builder: (context, deduplication, child) {
            final stats = deduplication.getBufferStats();
            return Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  'State: ${deduplication.state.englishName}',
                  style: const TextStyle(color: Colors.white, fontSize: 10),
                ),
                Text(
                  'Stability: ${(deduplication.stabilityProgress * 100).toInt()}%',
                  style: const TextStyle(color: Colors.white, fontSize: 10),
                ),
                Text(
                  'Candidate: ${deduplication.currentCandidate ?? "none"}',
                  style: const TextStyle(color: Colors.white, fontSize: 10),
                ),
                if (_lastResult != null)
                  Text(
                    'Last: ${_lastResult!.label} (${(_lastResult!.confidence * 100).toInt()}%)',
                    style: const TextStyle(color: Colors.white, fontSize: 10),
                  ),
              ],
            );
          },
        ),
      ),
    );
  }

  void _showSettings() {
    showModalBottomSheet(
      context: context,
      backgroundColor: const Color(0xFF1C2128),
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.vertical(top: Radius.circular(20)),
      ),
      builder: (context) => _buildSettingsSheet(),
    );
  }

  Widget _buildSettingsSheet() {
    return Consumer<DeduplicationService>(
      builder: (context, deduplication, child) {
        final config = deduplication.config;
        
        return Padding(
          padding: const EdgeInsets.all(24),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              // Header
              Row(
                children: [
                  const Icon(Icons.settings_rounded, color: Colors.white),
                  const SizedBox(width: 12),
                  const Text(
                    'الإعدادات',
                    style: TextStyle(
                      color: Colors.white,
                      fontSize: 20,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  const Spacer(),
                  IconButton(
                    icon: const Icon(Icons.close, color: Colors.white70),
                    onPressed: () => Navigator.pop(context),
                  ),
                ],
              ),
              const SizedBox(height: 24),
              
              // Sensitivity preset
              const Text(
                'حساسية التعرف',
                style: TextStyle(color: Colors.white70, fontSize: 14),
              ),
              const SizedBox(height: 12),
              Row(
                children: [
                  _buildPresetButton(
                    'سريع',
                    Icons.speed_rounded,
                    config == DeduplicationConfig.fast,
                    () {
                      deduplication.updateConfig(DeduplicationConfig.fast);
                      Navigator.pop(context);
                    },
                  ),
                  const SizedBox(width: 12),
                  _buildPresetButton(
                    'متوازن',
                    Icons.balance_rounded,
                    config == DeduplicationConfig.defaultConfig,
                    () {
                      deduplication.updateConfig(DeduplicationConfig.defaultConfig);
                      Navigator.pop(context);
                    },
                  ),
                  const SizedBox(width: 12),
                  _buildPresetButton(
                    'دقيق',
                    Icons.verified_rounded,
                    config == DeduplicationConfig.accurate,
                    () {
                      deduplication.updateConfig(DeduplicationConfig.accurate);
                      Navigator.pop(context);
                    },
                  ),
                ],
              ),
              const SizedBox(height: 24),
              
              // Reset button
              SizedBox(
                width: double.infinity,
                child: OutlinedButton.icon(
                  onPressed: () {
                    deduplication.reset();
                    Navigator.pop(context);
                  },
                  icon: const Icon(Icons.refresh_rounded),
                  label: const Text('إعادة تعيين'),
                  style: OutlinedButton.styleFrom(
                    foregroundColor: Colors.white70,
                    side: const BorderSide(color: Colors.white30),
                    padding: const EdgeInsets.symmetric(vertical: 16),
                  ),
                ),
              ),
              const SizedBox(height: 16),
            ],
          ),
        );
      },
    );
  }

  Widget _buildPresetButton(
    String label,
    IconData icon,
    bool isSelected,
    VoidCallback onPressed,
  ) {
    return Expanded(
      child: Material(
        color: isSelected 
            ? const Color(0xFF1E88E5) 
            : Colors.white.withOpacity(0.1),
        borderRadius: BorderRadius.circular(12),
        child: InkWell(
          onTap: onPressed,
          borderRadius: BorderRadius.circular(12),
          child: Padding(
            padding: const EdgeInsets.symmetric(vertical: 16),
            child: Column(
              children: [
                Icon(
                  icon,
                  color: isSelected ? Colors.white : Colors.white70,
                ),
                const SizedBox(height: 8),
                Text(
                  label,
                  style: TextStyle(
                    color: isSelected ? Colors.white : Colors.white70,
                    fontSize: 12,
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
