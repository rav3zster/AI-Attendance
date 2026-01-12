import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'face_box_painter.dart';

class CameraPreviewWidget extends StatelessWidget {
  const CameraPreviewWidget({
    super.key,
    required this.cameraController,
    this.faceBoxes = const [],
    this.isRecognized = false,
    this.statusWidget,
    this.isFrontCamera,
    this.rotation,
  });

  final CameraController? cameraController;
  final List<Rect> faceBoxes;
  final bool isRecognized;
  final Widget? statusWidget;
  final bool? isFrontCamera;
  final InputImageRotation? rotation;

  @override
  Widget build(BuildContext context) {
    final controller = cameraController;
    return Container(
      decoration: BoxDecoration(
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: Colors.grey.shade300, width: 2),
        boxShadow: [
          BoxShadow(
            color: Colors.black.withValues(alpha: 0.1),
            blurRadius: 8,
            offset: const Offset(0, 4),
          ),
        ],
      ),
      child: ClipRRect(
        borderRadius: BorderRadius.circular(14),
        child: (controller?.value.isInitialized ?? false)
            ? Center(
                child: AspectRatio(
                  aspectRatio: controller!.value.aspectRatio,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      CameraPreview(controller),
                      if (faceBoxes.isNotEmpty)
                        CustomPaint(
                          painter: FaceBoxPainter(
                            rects: faceBoxes,
                            isRecognized: isRecognized,
                            imageSize: controller.value.previewSize,
                            rotation: rotation,
                            isFrontCamera:
                                isFrontCamera ??
                                controller.description.lensDirection ==
                                    CameraLensDirection.front,
                          ),
                        ),
                      if (statusWidget != null)
                        Positioned(
                          left: 16,
                          right: 16,
                          bottom: 16,
                          child: statusWidget!,
                        ),
                    ],
                  ),
                ),
              )
            : const Center(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 16),
                    Text(
                      'Initializing camera...',
                      style: TextStyle(color: Colors.grey),
                    ),
                  ],
                ),
              ),
      ),
    );
  }
}
