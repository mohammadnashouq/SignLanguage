import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import '../models/recognition_state.dart';

/// Widget for displaying recognized Arabic text with controls.
/// 
/// Features:
/// - RTL Arabic text display
/// - Copy, clear, and backspace controls
/// - Visual feedback for recognition state
/// - Animated text updates
class TextDisplayWidget extends StatefulWidget {
  /// The accumulated recognized text
  final String text;
  
  /// Current recognition state
  final RecognitionState state;
  
  /// Stability progress (0.0 to 1.0)
  final double stabilityProgress;
  
  /// Current candidate being recognized
  final String? currentCandidate;
  
  /// Callback when clear is pressed
  final VoidCallback? onClear;
  
  /// Callback when backspace is pressed
  final VoidCallback? onBackspace;
  
  /// Callback when space is pressed
  final VoidCallback? onSpace;

  const TextDisplayWidget({
    super.key,
    required this.text,
    required this.state,
    this.stabilityProgress = 0.0,
    this.currentCandidate,
    this.onClear,
    this.onBackspace,
    this.onSpace,
  });

  @override
  State<TextDisplayWidget> createState() => _TextDisplayWidgetState();
}

class _TextDisplayWidgetState extends State<TextDisplayWidget>
    with SingleTickerProviderStateMixin {
  late AnimationController _pulseController;
  late Animation<double> _pulseAnimation;

  @override
  void initState() {
    super.initState();
    _pulseController = AnimationController(
      duration: const Duration(milliseconds: 1000),
      vsync: this,
    );
    _pulseAnimation = Tween<double>(begin: 1.0, end: 1.1).animate(
      CurvedAnimation(parent: _pulseController, curve: Curves.easeInOut),
    );
  }

  @override
  void didUpdateWidget(TextDisplayWidget oldWidget) {
    super.didUpdateWidget(oldWidget);
    
    // Pulse animation when new letter is added
    if (widget.text.length > oldWidget.text.length) {
      _pulseController.forward().then((_) => _pulseController.reverse());
    }
  }

  @override
  void dispose() {
    _pulseController.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      margin: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: const Color(0xFF1C2128),
        borderRadius: BorderRadius.circular(20),
        border: Border.all(
          color: _getBorderColor(),
          width: 2,
        ),
        boxShadow: [
          BoxShadow(
            color: _getBorderColor().withOpacity(0.3),
            blurRadius: 15,
            spreadRadius: 2,
          ),
        ],
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          // Status bar
          _buildStatusBar(),
          
          // Text display area
          _buildTextArea(),
          
          // Control buttons
          _buildControlBar(),
        ],
      ),
    );
  }

  Widget _buildStatusBar() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      decoration: BoxDecoration(
        color: _getStatusColor().withOpacity(0.1),
        borderRadius: const BorderRadius.vertical(top: Radius.circular(18)),
      ),
      child: Row(
        children: [
          // State indicator
          Container(
            width: 8,
            height: 8,
            decoration: BoxDecoration(
              color: _getStatusColor(),
              shape: BoxShape.circle,
              boxShadow: [
                BoxShadow(
                  color: _getStatusColor().withOpacity(0.5),
                  blurRadius: 4,
                  spreadRadius: 1,
                ),
              ],
            ),
          ),
          const SizedBox(width: 8),
          
          // State text
          Text(
            widget.state.arabicName,
            style: TextStyle(
              color: _getStatusColor(),
              fontSize: 12,
              fontWeight: FontWeight.w500,
            ),
          ),
          
          const Spacer(),
          
          // Current candidate preview
          if (widget.currentCandidate != null && 
              widget.state == RecognitionState.signing)
            _buildCandidatePreview(),
          
          // Stability progress
          if (widget.state == RecognitionState.signing)
            _buildStabilityIndicator(),
        ],
      ),
    );
  }

  Widget _buildCandidatePreview() {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 4),
      decoration: BoxDecoration(
        color: Colors.blue.withOpacity(0.2),
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(
            widget.currentCandidate!,
            style: const TextStyle(
              color: Colors.blue,
              fontSize: 18,
              fontWeight: FontWeight.bold,
            ),
          ),
          const SizedBox(width: 4),
          Text(
            '${(widget.stabilityProgress * 100).toInt()}%',
            style: TextStyle(
              color: Colors.blue.withOpacity(0.7),
              fontSize: 10,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildStabilityIndicator() {
    return Container(
      width: 60,
      height: 4,
      margin: const EdgeInsets.only(right: 8),
      decoration: BoxDecoration(
        color: Colors.white.withOpacity(0.1),
        borderRadius: BorderRadius.circular(2),
      ),
      child: FractionallySizedBox(
        alignment: Alignment.centerLeft,
        widthFactor: widget.stabilityProgress,
        child: Container(
          decoration: BoxDecoration(
            gradient: LinearGradient(
              colors: [
                Colors.blue.withOpacity(0.5),
                Colors.blue,
              ],
            ),
            borderRadius: BorderRadius.circular(2),
          ),
        ),
      ),
    );
  }

  Widget _buildTextArea() {
    return ScaleTransition(
      scale: _pulseAnimation,
      child: Container(
        width: double.infinity,
        constraints: const BoxConstraints(minHeight: 100),
        padding: const EdgeInsets.all(20),
        child: widget.text.isEmpty
            ? _buildPlaceholder()
            : _buildText(),
      ),
    );
  }

  Widget _buildPlaceholder() {
    return Center(
      child: Column(
        children: [
          Icon(
            Icons.sign_language,
            size: 40,
            color: Colors.white.withOpacity(0.2),
          ),
          const SizedBox(height: 8),
          Text(
            'قم بإشارة حرف للبدء',
            style: TextStyle(
              color: Colors.white.withOpacity(0.3),
              fontSize: 16,
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildText() {
    return Text(
      widget.text,
      textAlign: TextAlign.right,
      textDirection: TextDirection.rtl,
      style: const TextStyle(
        color: Colors.white,
        fontSize: 28,
        fontWeight: FontWeight.w500,
        letterSpacing: 2,
        height: 1.5,
      ),
    );
  }

  Widget _buildControlBar() {
    return Container(
      padding: const EdgeInsets.all(12),
      decoration: BoxDecoration(
        color: Colors.black.withOpacity(0.2),
        borderRadius: const BorderRadius.vertical(bottom: Radius.circular(18)),
      ),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceEvenly,
        children: [
          // Copy button
          _buildControlButton(
            icon: Icons.copy_rounded,
            label: 'نسخ',
            onPressed: widget.text.isNotEmpty ? _copyText : null,
          ),
          
          // Space button
          _buildControlButton(
            icon: Icons.space_bar_rounded,
            label: 'مسافة',
            onPressed: widget.onSpace,
          ),
          
          // Backspace button
          _buildControlButton(
            icon: Icons.backspace_rounded,
            label: 'حذف',
            onPressed: widget.text.isNotEmpty ? widget.onBackspace : null,
          ),
          
          // Clear button
          _buildControlButton(
            icon: Icons.clear_rounded,
            label: 'مسح',
            onPressed: widget.text.isNotEmpty ? widget.onClear : null,
            isDestructive: true,
          ),
        ],
      ),
    );
  }

  Widget _buildControlButton({
    required IconData icon,
    required String label,
    VoidCallback? onPressed,
    bool isDestructive = false,
  }) {
    final isEnabled = onPressed != null;
    final color = isDestructive 
        ? (isEnabled ? Colors.red : Colors.red.withOpacity(0.3))
        : (isEnabled ? Colors.white : Colors.white.withOpacity(0.3));

    return InkWell(
      onTap: onPressed,
      borderRadius: BorderRadius.circular(12),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(icon, color: color, size: 22),
            const SizedBox(height: 4),
            Text(
              label,
              style: TextStyle(
                color: color,
                fontSize: 10,
              ),
            ),
          ],
        ),
      ),
    );
  }

  void _copyText() {
    if (widget.text.isNotEmpty) {
      Clipboard.setData(ClipboardData(text: widget.text));
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: const Text(
            'تم نسخ النص',
            textAlign: TextAlign.center,
          ),
          backgroundColor: const Color(0xFF1E88E5),
          behavior: SnackBarBehavior.floating,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(10),
          ),
          duration: const Duration(seconds: 1),
        ),
      );
    }
  }

  Color _getBorderColor() {
    switch (widget.state) {
      case RecognitionState.idle:
        return Colors.white.withOpacity(0.1);
      case RecognitionState.signing:
        return Colors.blue.withOpacity(0.5);
      case RecognitionState.stable:
        return Colors.green;
      case RecognitionState.cooldown:
        return Colors.orange.withOpacity(0.5);
    }
  }

  Color _getStatusColor() {
    switch (widget.state) {
      case RecognitionState.idle:
        return Colors.grey;
      case RecognitionState.signing:
        return Colors.blue;
      case RecognitionState.stable:
        return Colors.green;
      case RecognitionState.cooldown:
        return Colors.orange;
    }
  }
}
