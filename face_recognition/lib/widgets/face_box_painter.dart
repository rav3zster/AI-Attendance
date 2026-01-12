import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

class FaceBoxPainter extends CustomPainter {
  const FaceBoxPainter({
    required this.rects,
    this.isRecognized = false,
    this.imageSize,
    this.widgetSize,
    this.rotation,
    this.isFrontCamera = false,
  });

  final List<Rect> rects;
  final bool isRecognized;
  final Size? imageSize;
  final Size? widgetSize;
  final InputImageRotation? rotation;
  final bool isFrontCamera;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = isRecognized ? Colors.greenAccent : Colors.blueAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3;

    final shadowPaint = Paint()
      ..color = Colors.black26
      ..style = PaintingStyle.stroke
      ..strokeWidth = 5;

    final image = imageSize;
    final rot = rotation ?? InputImageRotation.rotation0deg;

    for (final rect in rects) {
      final transformedRect = image == null
          ? rect
          : _transformRect(
              rect,
              size,
              image,
              rot,
              isFrontCamera,
            );

      // Draw shadow for depth
      canvas.drawRect(transformedRect.translate(2, 2), shadowPaint);

      // Draw main rectangle
      canvas.drawRect(transformedRect, paint);

      // Draw corner indicators for modern look
      _drawCornerIndicators(canvas, transformedRect, isRecognized);
    }
  }

  Rect _transformRect(
    Rect rect,
    Size canvasSize,
    Size imageSize,
    InputImageRotation rotation,
    bool isFrontCamera,
  ) {
    double translateX(double x) {
      switch (rotation) {
        case InputImageRotation.rotation90deg:
          return x * canvasSize.width / imageSize.height;
        case InputImageRotation.rotation270deg:
          return canvasSize.width - x * canvasSize.width / imageSize.height;
        case InputImageRotation.rotation180deg:
          return canvasSize.width - x * canvasSize.width / imageSize.width;
        case InputImageRotation.rotation0deg:
          return x * canvasSize.width / imageSize.width;
      }
    }

    double translateY(double y) {
      switch (rotation) {
        case InputImageRotation.rotation90deg:
        case InputImageRotation.rotation270deg:
          return y * canvasSize.height / imageSize.width;
        case InputImageRotation.rotation180deg:
          return canvasSize.height - y * canvasSize.height / imageSize.height;
        case InputImageRotation.rotation0deg:
          return y * canvasSize.height / imageSize.height;
      }
    }

    if (isFrontCamera) {
      final left = canvasSize.width - translateX(rect.right);
      final right = canvasSize.width - translateX(rect.left);
      return Rect.fromLTRB(
        left,
        translateY(rect.top),
        right,
        translateY(rect.bottom),
      );
    }

    return Rect.fromLTRB(
      translateX(rect.left),
      translateY(rect.top),
      translateX(rect.right),
      translateY(rect.bottom),
    );
  }

  void _drawCornerIndicators(Canvas canvas, Rect rect, bool recognized) {
    final cornerPaint = Paint()
      ..color = recognized ? Colors.greenAccent : Colors.blueAccent
      ..style = PaintingStyle.fill;

    const cornerSize = 20.0;
    const cornerThickness = 4.0;

    // Top-left corner
    canvas.drawRect(
      Rect.fromLTWH(rect.left, rect.top, cornerSize, cornerThickness),
      cornerPaint,
    );
    canvas.drawRect(
      Rect.fromLTWH(rect.left, rect.top, cornerThickness, cornerSize),
      cornerPaint,
    );

    // Top-right corner
    canvas.drawRect(
      Rect.fromLTWH(
        rect.right - cornerSize,
        rect.top,
        cornerSize,
        cornerThickness,
      ),
      cornerPaint,
    );
    canvas.drawRect(
      Rect.fromLTWH(
        rect.right - cornerThickness,
        rect.top,
        cornerThickness,
        cornerSize,
      ),
      cornerPaint,
    );

    // Bottom-left corner
    canvas.drawRect(
      Rect.fromLTWH(
        rect.left,
        rect.bottom - cornerThickness,
        cornerSize,
        cornerThickness,
      ),
      cornerPaint,
    );
    canvas.drawRect(
      Rect.fromLTWH(
        rect.left,
        rect.bottom - cornerSize,
        cornerThickness,
        cornerSize,
      ),
      cornerPaint,
    );

    // Bottom-right corner
    canvas.drawRect(
      Rect.fromLTWH(
        rect.right - cornerSize,
        rect.bottom - cornerThickness,
        cornerSize,
        cornerThickness,
      ),
      cornerPaint,
    );
    canvas.drawRect(
      Rect.fromLTWH(
        rect.right - cornerThickness,
        rect.bottom - cornerSize,
        cornerThickness,
        cornerSize,
      ),
      cornerPaint,
    );
  }

  @override
  bool shouldRepaint(covariant FaceBoxPainter oldDelegate) {
    return rects != oldDelegate.rects ||
        isRecognized != oldDelegate.isRecognized;
  }
}
