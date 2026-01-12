import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/services.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

class MlKitInputImage {
  MlKitInputImage._();

  static const Map<DeviceOrientation, int> _orientationDegrees = {
    DeviceOrientation.portraitUp: 0,
    DeviceOrientation.landscapeLeft: 90,
    DeviceOrientation.portraitDown: 180,
    DeviceOrientation.landscapeRight: 270,
  };

  static InputImage? fromCameraImage(
    CameraImage image,
    CameraController controller,
  ) {
    final rotation = _rotationFromController(controller);
    if (rotation == null) {
      return null;
    }

    if (Platform.isAndroid) {
      // ML Kit on Android is most reliable with NV21.
      // If the camera stream is already NV21 (often with a single plane), use it directly.
      // Otherwise convert YUV_420_888 planes (Y, U, V) to a tightly-packed NV21 buffer.
      final Uint8List nv21;
      final int bytesPerRow;
      if (image.planes.length == 1) {
        nv21 = image.planes.first.bytes;
        // NV21 buffers from the camera may contain row padding; honor the stride.
        bytesPerRow = image.planes.first.bytesPerRow;
      } else if (image.planes.length == 3) {
        nv21 = _yuv420ToNv21(image);
        // We pack tightly in _yuv420ToNv21.
        bytesPerRow = image.width;
      } else {
        return null;
      }
      return InputImage.fromBytes(
        bytes: nv21,
        metadata: InputImageMetadata(
          size: Size(image.width.toDouble(), image.height.toDouble()),
          rotation: rotation,
          format: InputImageFormat.nv21,
          bytesPerRow: bytesPerRow,
        ),
      );
    }

    // iOS (and others): use the raw single plane when available.
    final format = _inputImageFormat(image);
    if (format == null) {
      return null;
    }

    if (image.planes.isEmpty) {
      return null;
    }

    final bytes = image.planes.first.bytes;
    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: rotation,
        format: format,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  static InputImageRotation? _rotationFromController(
    CameraController controller,
  ) {
    // Device orientation can be null very early; default to portraitUp.
    final deviceOrientation = controller.value.deviceOrientation;
    final rotationCompensation =
        _orientationDegrees[deviceOrientation] ??
        _orientationDegrees[DeviceOrientation.portraitUp]!;

    final sensorOrientation = controller.description.sensorOrientation;

    // ML Kit wants the image rotation relative to the upright image.
    // This follows the official ML Kit camera stream samples.
    int rotationDegrees;
    if (Platform.isAndroid) {
      if (controller.description.lensDirection == CameraLensDirection.front) {
        rotationDegrees = (sensorOrientation + rotationCompensation) % 360;
      } else {
        rotationDegrees =
            (sensorOrientation - rotationCompensation + 360) % 360;
      }
    } else {
      // iOS camera images are already rotated differently; sensorOrientation is usually enough.
      rotationDegrees = sensorOrientation;
    }

    return InputImageRotationValue.fromRawValue(rotationDegrees);
  }

  static InputImageRotation? rotationFor(CameraController controller) {
    return _rotationFromController(controller);
  }

  static InputImageFormat? _inputImageFormat(CameraImage image) {
    final format = InputImageFormatValue.fromRawValue(image.format.raw);
    if (format != null) {
      return format;
    }

    // Fallbacks for some devices/drivers.
    return null;
  }

  static Uint8List _yuv420ToNv21(CameraImage image) {
    final int width = image.width;
    final int height = image.height;

    final Plane yPlane = image.planes[0];
    final Plane uPlane = image.planes[1];
    final Plane vPlane = image.planes[2];

    final int yRowStride = yPlane.bytesPerRow;
    final int uRowStride = uPlane.bytesPerRow;
    final int vRowStride = vPlane.bytesPerRow;
    final int uPixelStride = uPlane.bytesPerPixel ?? 1;
    final int vPixelStride = vPlane.bytesPerPixel ?? 1;

    final Uint8List out = Uint8List(width * height + (width * height ~/ 2));
    int outIndex = 0;

    // Copy Y plane honoring stride.
    for (int row = 0; row < height; row++) {
      final int rowStart = row * yRowStride;
      for (int col = 0; col < width; col++) {
        out[outIndex++] = yPlane.bytes[rowStart + col];
      }
    }

    // Interleave V and U bytes (NV21 = VU VU ...).
    final int uvHeight = height ~/ 2;
    final int uvWidth = width ~/ 2;
    for (int row = 0; row < uvHeight; row++) {
      final int uRowStart = row * uRowStride;
      final int vRowStart = row * vRowStride;
      for (int col = 0; col < uvWidth; col++) {
        final int uIndex = uRowStart + col * uPixelStride;
        final int vIndex = vRowStart + col * vPixelStride;
        out[outIndex++] = vPlane.bytes[vIndex];
        out[outIndex++] = uPlane.bytes[uIndex];
      }
    }

    return out;
  }
}
