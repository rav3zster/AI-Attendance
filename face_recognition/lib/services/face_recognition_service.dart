import 'dart:math';
import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';
import '../models/person.dart';
import '../utils/face_model_config.dart';
import '../utils/platform_info.dart';

class FaceMatch {
  final Person? person;
  final double bestSimilarity;
  final double threshold;

  const FaceMatch({
    required this.person,
    required this.bestSimilarity,
    required this.threshold,
  });
}

class _AffineInput {
  final double mean;
  final double std;
  final String label;

  const _AffineInput({
    required this.mean,
    required this.std,
    required this.label,
  });
}

class FaceRecognitionService {
  static final FaceRecognitionService _instance =
      FaceRecognitionService._internal();
  factory FaceRecognitionService() => _instance;
  FaceRecognitionService._internal();

  Interpreter? _interpreter;
  bool _isInitialized = false;
  Object? _initError;

  int _inputWidth = 112;
  int _inputHeight = 112;
  bool _inputIsNchw = false;
  String _inputTypeStr = 'unknown';
  double? _inputScale;
  int? _inputZeroPoint;

  List<int> _outputShape = const [1, 128];
  int _outputElementCount = 128;
  // Best-effort quantization params for int8/uint8 outputs.
  double? _outputScale;
  int? _outputZeroPoint;

  String _modelInfo = 'unknown';
  String _lastPreprocess = 'unknown';
  String _lastEmbeddingStats = 'none';

  String get modelInfo => _modelInfo;
  String get lastPreprocess => _lastPreprocess;
  String get lastEmbeddingStats => _lastEmbeddingStats;

  bool get isModelLoaded => _interpreter != null;
  Object? get initError => _initError;

  int expectedEmbeddingLength = 128;

  /// Public helper: normalize an embedding (sanitizes NaN/inf too).
  List<double> normalizeEmbedding(List<double> embedding) {
    return _sanitizeAndNormalize(embedding);
  }

  /// Public helper: average multiple embeddings and renormalize.
  /// Returns an empty/invalid vector unchanged if the input is empty.
  List<double> averageEmbeddings(List<List<double>> embeddings) {
    if (embeddings.isEmpty) return const [];
    final len = embeddings.first.length;
    final out = List<double>.filled(len, 0.0, growable: false);
    int count = 0;
    for (final e in embeddings) {
      if (e.length != len) continue;
      for (int i = 0; i < len; i++) {
        final v = e[i];
        out[i] += v.isFinite ? v : 0.0;
      }
      count++;
    }
    if (count <= 0) return _sanitizeAndNormalize(embeddings.first);
    for (int i = 0; i < len; i++) {
      out[i] /= count;
    }
    return _sanitizeAndNormalize(out);
  }

  bool get _isSupportedPlatform {
    if (kIsWeb) return false;
    // In widget tests, defaultTargetPlatform may be overridden, so rely on
    // runtime platform checks when available.
    return isAndroid || isIOS;
  }

  Future<void> initialize() async {
    if (_isInitialized) return;

    if (!_isSupportedPlatform) {
      _initError = UnsupportedError(
        'Face recognition model is only supported on Android/iOS.',
      );
      _isInitialized = true;
      return;
    }

    try {
      final options = InterpreterOptions()..threads = 4;

      // Different versions of tflite_flutter resolve asset keys slightly differently.
      // Try a few common keys so we don't silently fall back to dummy embeddings.
      _interpreter = await _loadInterpreterWithFallbacks(options, [
        // Preferred (Option B): configurable asset path.
        kFaceModelAssetPath,
        // Backward-compatible fallbacks.
        'assets/models/mobilefacenet.tflite',
        'models/mobilefacenet.tflite',
        'mobilefacenet.tflite',
      ]);

      if (_interpreter != null) {
        final inputTensor = _interpreter!.getInputTensor(0);
        final inShape = inputTensor.shape;
        // Common layouts:
        // - NHWC: [1, H, W, 3]
        // - NCHW: [1, 3, H, W]
        _inputIsNchw = false;
        if (inShape.length == 4) {
          if (inShape[3] == 3) {
            _inputHeight = inShape[1];
            _inputWidth = inShape[2];
            _inputIsNchw = false;
          } else if (inShape[1] == 3) {
            _inputHeight = inShape[2];
            _inputWidth = inShape[3];
            _inputIsNchw = true;
          } else {
            // Fallback: assume NHWC-like.
            _inputHeight = inShape[inShape.length - 3];
            _inputWidth = inShape[inShape.length - 2];
            _inputIsNchw = false;
          }
        } else if (inShape.length >= 4) {
          _inputHeight = inShape[inShape.length - 3];
          _inputWidth = inShape[inShape.length - 2];
          _inputIsNchw = false;
        }

        // Read input type + quantization params if present.
        try {
          _inputTypeStr = (inputTensor as dynamic).type.toString();
        } catch (_) {
          _inputTypeStr = 'unknown';
        }
        try {
          final dynamic qp = (inputTensor as dynamic).params;
          final dynamic scale = qp?.scale;
          final dynamic zeroPoint = qp?.zeroPoint;
          _inputScale = scale is num ? scale.toDouble() : null;
          _inputZeroPoint = zeroPoint is num ? zeroPoint.toInt() : null;
        } catch (_) {
          _inputScale = null;
          _inputZeroPoint = null;
        }

        final outputTensor = _interpreter!.getOutputTensor(0);
        _outputShape = outputTensor.shape;

        _outputElementCount = _product(_outputShape);

        // Robust embedding length inference:
        // - If output is 1-D: [N] -> N
        // - If output begins with batch 1: [1, ...] -> product / 1
        // - Otherwise: fall back to full product.
        if (_outputShape.length == 1) {
          expectedEmbeddingLength = _outputShape.first;
        } else if (_outputShape.isNotEmpty && _outputShape.first == 1) {
          expectedEmbeddingLength = _outputElementCount;
        } else {
          expectedEmbeddingLength = _outputElementCount;
        }

        // Try to read quantization params if present (for int8/uint8 models).
        // Different tflite_flutter versions expose this differently; so guard hard.
        try {
          final dynamic qp = (outputTensor as dynamic).params;
          final dynamic scale = qp?.scale;
          final dynamic zeroPoint = qp?.zeroPoint;
          _outputScale = scale is num ? scale.toDouble() : null;
          _outputZeroPoint = zeroPoint is num ? zeroPoint.toInt() : null;
        } catch (_) {
          _outputScale = null;
          _outputZeroPoint = null;
        }

        String outTypeStr = 'unknown';
        try {
          outTypeStr = (outputTensor as dynamic).type.toString();
        } catch (_) {}

        _modelInfo =
            'in=${inputTensor.shape} ${_inputIsNchw ? "NCHW" : "NHWC"} $_inputTypeStr '
            'out=$_outputShape $outTypeStr '
            'len=$expectedEmbeddingLength';

        debugPrint('Face model loaded: $_modelInfo');
      }

      _isInitialized = true;
      _initError = null;
    } catch (e) {
      debugPrint('Error initializing face recognition model: $e');
      _initError = e;
      _isInitialized = true;
    }
  }

  int _product(List<int> dims) {
    int p = 1;
    for (final d in dims) {
      p *= d;
    }
    return p;
  }

  Future<Interpreter?> _loadInterpreterWithFallbacks(
    InterpreterOptions options,
    List<String> candidates,
  ) async {
    Object? lastError;
    for (final key in candidates) {
      try {
        return await Interpreter.fromAsset(key, options: options);
      } catch (e) {
        lastError = e;
      }
    }
    if (lastError != null) {
      throw lastError;
    }
    return null;
  }

  Future<List<double>> extractFaceEmbedding(img.Image faceImage) async {
    if (!_isInitialized) {
      await initialize();
    }

    if (_interpreter == null) {
      throw StateError(
        'Face model not loaded. ${_initError == null ? '' : 'Init error: $_initError'}',
      );
    }

    final w = _inputWidth;
    final h = _inputHeight;
    // Resize to model input size.
    final resized = img.copyResize(faceImage, width: w, height: h);

    // Build input buffer according to input tensor type and layout.
    final inputTensor = _interpreter!.getInputTensor(0);
    String inTypeStr = _inputTypeStr;
    try {
      inTypeStr = (inputTensor as dynamic).type.toString();
    } catch (_) {}

    double affine(double v255, _AffineInput t) {
      // Avoid div-by-zero.
      final d = t.std == 0 ? 1.0 : t.std;
      return (v255 - t.mean) / d;
    }

    // Produces normalized float values (pre-quantization if needed).
    void fillFloat(
      List<double> buf, {
      required bool nchw,
      required _AffineInput mode,
      required bool bgr,
    }) {
      if (!nchw) {
        int idx = 0;
        for (int y = 0; y < h; y++) {
          for (int x = 0; x < w; x++) {
            final p = resized.getPixel(x, y);
            final r = p.r.toDouble();
            final g = p.g.toDouble();
            final b = p.b.toDouble();
            if (bgr) {
              buf[idx++] = affine(b, mode);
              buf[idx++] = affine(g, mode);
              buf[idx++] = affine(r, mode);
            } else {
              buf[idx++] = affine(r, mode);
              buf[idx++] = affine(g, mode);
              buf[idx++] = affine(b, mode);
            }
          }
        }
        return;
      }

      // NCHW: planar
      final plane = h * w;
      for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
          final p = resized.getPixel(x, y);
          final off = y * w + x;
          final r = p.r.toDouble();
          final g = p.g.toDouble();
          final b = p.b.toDouble();
          if (bgr) {
            buf[0 * plane + off] = affine(b, mode);
            buf[1 * plane + off] = affine(g, mode);
            buf[2 * plane + off] = affine(r, mode);
          } else {
            buf[0 * plane + off] = affine(r, mode);
            buf[1 * plane + off] = affine(g, mode);
            buf[2 * plane + off] = affine(b, mode);
          }
        }
      }
    }

    // Quantize float value into int8/uint8 using tensor params.
    int q(double v) {
      final scale = _inputScale ?? 1.0;
      final zp = _inputZeroPoint ?? 0;
      if (!scale.isFinite || scale == 0.0) return zp;
      final qq = (v / scale + zp).round();
      return qq;
    }

    List<int> inputShape;
    if (_inputIsNchw) {
      inputShape = [1, 3, h, w];
    } else {
      inputShape = [1, h, w, 3];
    }

    dynamic buildInputBuffer(_AffineInput mode, {required bool bgr}) {
      if (inTypeStr.contains('uint8') || inTypeStr.contains('kTfLiteUInt8')) {
        final buf = List<int>.filled(h * w * 3, 0, growable: false);
        final tmp = List<double>.filled(h * w * 3, 0.0, growable: false);
        fillFloat(tmp, nchw: _inputIsNchw, mode: mode, bgr: bgr);
        for (int i = 0; i < tmp.length; i++) {
          int vv = q(tmp[i]);
          if (vv < 0) vv = 0;
          if (vv > 255) vv = 255;
          buf[i] = vv;
        }
        return buf.reshape(inputShape);
      }
      if (inTypeStr.contains('int8') || inTypeStr.contains('kTfLiteInt8')) {
        final buf = List<int>.filled(h * w * 3, 0, growable: false);
        final tmp = List<double>.filled(h * w * 3, 0.0, growable: false);
        fillFloat(tmp, nchw: _inputIsNchw, mode: mode, bgr: bgr);
        for (int i = 0; i < tmp.length; i++) {
          int vv = q(tmp[i]);
          if (vv < -128) vv = -128;
          if (vv > 127) vv = 127;
          buf[i] = vv;
        }
        return buf.reshape(inputShape);
      }

      // float32
      final buf = List<double>.filled(h * w * 3, 0.0, growable: false);
      fillFloat(buf, nchw: _inputIsNchw, mode: mode, bgr: bgr);
      return buf.reshape(inputShape);
    }

    // Run inference
    // NOTE: tflite_flutter expects nested `List` outputs for many models.
    // The `.reshape()` helper creates a new nested structure, not a view.
    // If we pass `flatList.reshape(shape)` and then return `flatList`, it will
    // remain unchanged (all zeros). So we must allocate a nested buffer and
    // then flatten it after inference.
    final outputTensor = _interpreter!.getOutputTensor(0);
    final dynamic outType = (outputTensor as dynamic).type;

    dynamic makeNestedBuffer(List<int> shape, dynamic fillValue) {
      if (shape.isEmpty) return fillValue;
      final dim = shape.first;
      final rest = shape.sublist(1);
      return List.generate(
        dim,
        (_) => makeNestedBuffer(rest, fillValue),
        growable: false,
      );
    }

    void flattenIntoList(dynamic nested, List<dynamic> out) {
      if (nested is List) {
        for (final v in nested) {
          flattenIntoList(v, out);
        }
        return;
      }
      out.add(nested);
    }

    List<double> runWithInput(dynamic inputBuffer) {
      if (outType.toString().contains('float32') ||
          outType.toString().contains('kTfLiteFloat32')) {
        final nestedOut = makeNestedBuffer(_outputShape, 0.0);
        _interpreter!.run(inputBuffer, nestedOut);
        final flat = <dynamic>[];
        flattenIntoList(nestedOut, flat);
        return flat
            .map((e) => (e is num) ? e.toDouble() : 0.0)
            .toList(growable: false);
      }
      if (outType.toString().contains('uint8') ||
          outType.toString().contains('kTfLiteUInt8')) {
        final nestedOut = makeNestedBuffer(_outputShape, 0);
        _interpreter!.run(inputBuffer, nestedOut);
        final flat = <dynamic>[];
        flattenIntoList(nestedOut, flat);
        final out = flat
            .map((e) => (e is num) ? e.toInt() : 0)
            .toList(growable: false);
        final scale = _outputScale ?? 1.0;
        final zp = _outputZeroPoint ?? 0;
        return out.map((q) => (q - zp) * scale).toList(growable: false);
      }
      if (outType.toString().contains('int8') ||
          outType.toString().contains('kTfLiteInt8')) {
        final nestedOut = makeNestedBuffer(_outputShape, 0);
        _interpreter!.run(inputBuffer, nestedOut);
        final flat = <dynamic>[];
        flattenIntoList(nestedOut, flat);
        final out = flat
            .map((e) => (e is num) ? e.toInt() : 0)
            .toList(growable: false);
        final scale = _outputScale ?? 1.0;
        final zp = _outputZeroPoint ?? 0;
        return out.map((q) => (q - zp) * scale).toList(growable: false);
      }
      // Unknown output type: attempt float output buffer.
      final nestedOut = makeNestedBuffer(_outputShape, 0.0);
      _interpreter!.run(inputBuffer, nestedOut);
      final flat = <dynamic>[];
      flattenIntoList(nestedOut, flat);
      return flat
          .map((e) => (e is num) ? e.toDouble() : 0.0)
          .toList(growable: false);
    }

    // Try a small set of common preprocessing variants and keep the one that
    // produces a healthy (non-zero) embedding.
    // This handles models that expect BGR vs RGB or 0..255 vs normalized floats.
    // Affine presets on raw 0..255 pixels.
    // Common conventions:
    // - (x - 127.5) / 127.5  => [-1, 1]
    // - (x - 128) / 128
    // - (x - 127.5) / 128
    // - x / 255              => [0, 1]
    // - x                    => [0, 255]
    // - (x - 127.5) / 255    => [-0.5, 0.5]
    const m11_127_5_127_5 = _AffineInput(
      mean: 127.5,
      std: 127.5,
      label: 'm11_127.5_127.5',
    );
    const m11_128_128 = _AffineInput(
      mean: 128.0,
      std: 128.0,
      label: 'm11_128_128',
    );
    const m11_127_5_128 = _AffineInput(
      mean: 127.5,
      std: 128.0,
      label: 'm11_127.5_128',
    );
    const z01_0_255 = _AffineInput(mean: 0.0, std: 255.0, label: 'z01_0_255');
    const z255_0_1 = _AffineInput(mean: 0.0, std: 1.0, label: 'z255_0_1');
    const m05_127_5_255 = _AffineInput(
      mean: 127.5,
      std: 255.0,
      label: 'm05_127.5_255',
    );

    final preferred =
        kFaceInputNormalization == FaceInputNormalization.minus1to1
        ? m11_127_5_127_5
        : z01_0_255;

    final variants = <({bool bgr, _AffineInput scale, String label})>[
      (bgr: false, scale: preferred, label: 'rgb_${preferred.label}'),
      (bgr: true, scale: preferred, label: 'bgr_${preferred.label}'),

      (
        bgr: false,
        scale: m11_127_5_127_5,
        label: 'rgb_${m11_127_5_127_5.label}',
      ),
      (
        bgr: true,
        scale: m11_127_5_127_5,
        label: 'bgr_${m11_127_5_127_5.label}',
      ),

      (bgr: false, scale: m11_128_128, label: 'rgb_${m11_128_128.label}'),
      (bgr: true, scale: m11_128_128, label: 'bgr_${m11_128_128.label}'),

      (bgr: false, scale: m11_127_5_128, label: 'rgb_${m11_127_5_128.label}'),
      (bgr: true, scale: m11_127_5_128, label: 'bgr_${m11_127_5_128.label}'),

      (bgr: false, scale: z01_0_255, label: 'rgb_${z01_0_255.label}'),
      (bgr: true, scale: z01_0_255, label: 'bgr_${z01_0_255.label}'),

      (bgr: false, scale: z255_0_1, label: 'rgb_${z255_0_1.label}'),
      (bgr: true, scale: z255_0_1, label: 'bgr_${z255_0_1.label}'),

      (bgr: false, scale: m05_127_5_255, label: 'rgb_${m05_127_5_255.label}'),
      (bgr: true, scale: m05_127_5_255, label: 'bgr_${m05_127_5_255.label}'),
    ];

    List<double> chosen = const [];
    double chosenNorm = -1.0;
    String chosenLabel = 'unknown';

    for (final v in variants) {
      final out = runWithInput(buildInputBuffer(v.scale, bgr: v.bgr));
      final take = min(max(1, expectedEmbeddingLength), out.length);
      final emb = out.sublist(0, take);
      final n = embeddingNorm(emb);
      if (n.isFinite && n > chosenNorm) {
        chosen = emb;
        chosenNorm = n;
        chosenLabel = v.label;
      }
      // Early exit if we got something clearly non-zero.
      if (chosenNorm.isFinite && chosenNorm > 1e-3) {
        // Good enough.
        break;
      }
    }

    _lastPreprocess = chosenLabel;

    // Record debug stats before normalization so UI can show what's going on.
    if (chosen.isEmpty) {
      _lastEmbeddingStats = 'empty';
    } else {
      double minV = chosen.first;
      double maxV = chosen.first;
      int zeroCount = 0;
      for (final v in chosen) {
        if (!v.isFinite) continue;
        if (v == 0.0) zeroCount++;
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      final rawNorm = embeddingNorm(chosen);
      _lastEmbeddingStats =
          'len=${chosen.length} rawNorm=${rawNorm.isFinite ? rawNorm.toStringAsFixed(6) : 'NaN'} '
          'min=${minV.isFinite ? minV.toStringAsFixed(6) : 'NaN'} '
          'max=${maxV.isFinite ? maxV.toStringAsFixed(6) : 'NaN'} '
          'zeros=$zeroCount';
    }

    final normalized = _sanitizeAndNormalize(chosen);
    return normalized;
  }

  /// Combine two embeddings by averaging and renormalizing.
  /// Useful to reduce front-camera mirroring differences.
  List<double> combineEmbeddings(List<double> a, List<double> b) {
    if (a.length != b.length) {
      return _sanitizeAndNormalize(a);
    }
    final out = List<double>.filled(a.length, 0.0, growable: false);
    for (int i = 0; i < a.length; i++) {
      final av = a[i];
      final bv = b[i];
      out[i] = (av.isFinite ? av : 0.0) * 0.5 + (bv.isFinite ? bv : 0.0) * 0.5;
    }
    return _sanitizeAndNormalize(out);
  }

  List<double> _sanitizeAndNormalize(List<double> vector) {
    final sanitized = List<double>.from(vector, growable: false);
    double sum = 0.0;
    for (int i = 0; i < sanitized.length; i++) {
      final v = sanitized[i];
      if (!v.isFinite) {
        sanitized[i] = 0.0;
        continue;
      }
      sum += v * v;
    }
    final norm = sqrt(sum);
    if (!norm.isFinite || norm < 1e-12) {
      return sanitized;
    }
    return sanitized.map((v) => v / norm).toList(growable: false);
  }

  double embeddingNorm(List<double> vector) {
    double sum = 0.0;
    for (final v in vector) {
      if (!v.isFinite) return double.nan;
      sum += v * v;
    }
    final n = sqrt(sum);
    return n;
  }

  bool isValidEmbedding(List<double> vector) {
    if (vector.length != expectedEmbeddingLength) return false;
    final n = embeddingNorm(vector);
    return n.isFinite && n > 1e-12;
  }

  double calculateSimilarity(List<double> embedding1, List<double> embedding2) {
    if (embedding1.length != embedding2.length) return 0.0;

    // Calculate cosine similarity
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;

    for (int i = 0; i < embedding1.length; i++) {
      final a = embedding1[i];
      final b = embedding2[i];
      if (!a.isFinite || !b.isFinite) {
        return 0.0;
      }
      dotProduct += a * b;
      norm1 += a * a;
      norm2 += b * b;
    }

    if (norm1 == 0.0 || norm2 == 0.0) return 0.0;

    final denom = sqrt(norm1) * sqrt(norm2);
    if (!denom.isFinite || denom == 0.0) return 0.0;
    final s = dotProduct / denom;
    return s.isFinite ? s : 0.0;
  }

  Person? recognizeFace(
    List<double> faceEmbedding,
    List<Person> knownPersons, {
    double threshold = 0.7,
  }) {
    return matchEmbedding(
      faceEmbedding,
      knownPersons,
      threshold: threshold,
    ).person;
  }

  FaceMatch matchEmbedding(
    List<double> faceEmbedding,
    List<Person> knownPersons, {
    double threshold = 0.35,
  }) {
    double bestSimilarity = -1.0;
    Person? bestMatch;

    for (final person in knownPersons) {
      // If multiple embeddings are available, match against all and take max.
      double bestForPerson = -1.0;
      for (final sample in person.embeddingsForMatching) {
        final s = calculateSimilarity(faceEmbedding, sample);
        if (s > bestForPerson) bestForPerson = s;
      }

      if (bestForPerson > bestSimilarity) {
        bestSimilarity = bestForPerson;
        bestMatch = person;
      }
    }

    if (bestSimilarity.isFinite && bestSimilarity >= threshold) {
      return FaceMatch(
        person: bestMatch,
        bestSimilarity: bestSimilarity,
        threshold: threshold,
      );
    }
    return FaceMatch(
      person: null,
      bestSimilarity: bestSimilarity.isFinite ? bestSimilarity : -1.0,
      threshold: threshold,
    );
  }

  img.Image? cropFaceFromImage(img.Image image, Rect faceRect) {
    return cropAlignFace(image, faceRect);
  }

  /// Crop a padded square around the face. If [leftEye] and [rightEye] are
  /// provided (in the original image coordinate space), rotate the crop so the
  /// eyes become horizontal.
  img.Image? cropAlignFace(
    img.Image image,
    Rect faceRect, {
    Offset? leftEye,
    Offset? rightEye,
  }) {
    // MobileFaceNet is much more stable when the crop is roughly square.
    final cx = faceRect.center.dx;
    final cy = faceRect.center.dy;
    final side = max(faceRect.width, faceRect.height) * 1.35;

    final leftF = cx - side / 2;
    final topF = cy - side / 2;

    final left = max(0, leftF.floor());
    final top = max(0, topF.floor());
    final right = min(image.width, (leftF + side).ceil());
    final bottom = min(image.height, (topF + side).ceil());

    final width = right - left;
    final height = bottom - top;

    if (width <= 1 || height <= 1) return null;

    img.Image crop = img.copyCrop(
      image,
      x: left,
      y: top,
      width: width,
      height: height,
    );

    if (leftEye == null || rightEye == null) {
      return crop;
    }

    // Map eyes into the crop coordinate space.
    final lx = leftEye.dx - left;
    final ly = leftEye.dy - top;
    final rx = rightEye.dx - left;
    final ry = rightEye.dy - top;
    if (!(lx.isFinite && ly.isFinite && rx.isFinite && ry.isFinite)) {
      return crop;
    }

    final dx = rx - lx;
    final dy = ry - ly;
    if (dx.abs() < 1e-3) {
      return crop;
    }

    final angleRad = atan2(dy, dx);
    final angleDeg = angleRad * 180.0 / pi;

    // Rotate to make eyes horizontal.
    final rotated = img.copyRotate(crop, angle: -angleDeg);
    final minSide = min(rotated.width, rotated.height);
    final cx2 = (rotated.width - minSide) ~/ 2;
    final cy2 = (rotated.height - minSide) ~/ 2;
    crop = img.copyCrop(
      rotated,
      x: cx2,
      y: cy2,
      width: minSide,
      height: minSide,
    );
    return crop;
  }

  img.Image convertCameraImageToImage(CameraImage cameraImage) {
    final int width = cameraImage.width;
    final int height = cameraImage.height;

    final img.Image image = img.Image(width: width, height: height);

    final Plane plane = cameraImage.planes[0];

    for (int x = 0; x < width; x++) {
      for (int y = 0; y < height; y++) {
        final int offset = y * plane.bytesPerRow + x;
        final int pixel = plane.bytes[offset];
        image.setPixelRgb(x, y, pixel, pixel, pixel);
      }
    }

    return image;
  }
}
