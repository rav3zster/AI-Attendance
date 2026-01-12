import 'dart:async';
import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:path/path.dart' as path;
import 'package:path_provider/path_provider.dart';
import '../models/person.dart';
import '../models/attendance_record.dart';
import '../services/database_service.dart';
import '../services/face_recognition_service.dart';
import '../utils/mlkit_input_image.dart';
import '../widgets/status_card.dart';
import '../widgets/face_box_painter.dart';

class TakeAttendanceScreen extends StatefulWidget {
  const TakeAttendanceScreen({super.key});

  @override
  State<TakeAttendanceScreen> createState() => _TakeAttendanceScreenState();
}

class _TakeAttendanceScreenState extends State<TakeAttendanceScreen> {
  late final FaceDetector _faceDetector;
  late final FaceDetector _stillFaceDetector;
  late final FaceRecognitionService _faceRecognitionService;

  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  List<Person> _registeredPersons = [];
  List<Rect> _currentBoxes = [];
  String _status = 'Initializing camera...';
  String _recognizedPerson = '';
  bool _isProcessing = false;
  bool _isStreamBusy = false;
  bool _isCapturingStill = false;
  bool _attendanceMarked = false;
  DateTime? _lastRecognitionTime;
  Person? _currentRecognizedPerson;
  double _currentConfidence = 0.0;
  double _lastBestSimilarity = 0.0;
  int _regEmbeddingLen = 0;
  double _regEmbeddingNorm = 0.0;
  bool _regEmbeddingValid = false;
  double _curEmbeddingNorm = 0.0;
  bool _curEmbeddingValid = false;
  double _firstTwoRegSimilarity = 0.0;
  String _livenessDebug = '';

  // Liveness (blink + head turn) state.
  bool _eyesOpenSeen = false;
  bool _eyesClosedSeen = false;
  bool _blinkDetected = false;
  bool _headTurnDetected = false;
  bool _livenessPassed = false;
  String _livenessInstruction = 'Please blink your eyes';

  @override
  void initState() {
    super.initState();
    _resetLivenessProgress();
    _faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.fast,
        enableContours: false,
        enableClassification: true, // Required for eye open probabilities.
        enableLandmarks: true,
        enableTracking: true,
        minFaceSize: 0.1, // Allow smaller faces to be detected
      ),
    );
    // For still capture recognition, prefer accurate mode so we get stable
    // bounding boxes + reliable eye landmarks (matches registration flow).
    _stillFaceDetector = FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.accurate,
        enableContours: false,
        enableClassification: false,
        enableLandmarks: true,
      ),
    );
    _faceRecognitionService = FaceRecognitionService();
    unawaited(_init());
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    _stillFaceDetector.close();
    super.dispose();
  }

  void _resetLivenessProgress() {
    // Reset the blink + head turn requirements so a new session starts cleanly.
    _eyesOpenSeen = false;
    _eyesClosedSeen = false;
    _blinkDetected = false;
    _headTurnDetected = false;
    _livenessPassed = false;
    _livenessInstruction = 'Please blink your eyes';
    _livenessDebug = '';
  }

  void _updateLiveness(Face face) {
    bool updated = false;

    // Blink: open (>0.7) -> closed (<0.3) -> open (>0.7).
    final leftProb = face.leftEyeOpenProbability;
    final rightProb = face.rightEyeOpenProbability;
    final hasEyeProbs = leftProb != null && rightProb != null;
    final eyesOpen = hasEyeProbs && leftProb! > 0.7 && rightProb! > 0.7;
    final eyesClosed = hasEyeProbs && leftProb! < 0.3 && rightProb! < 0.3;

    if (!_blinkDetected) {
      if (!_eyesOpenSeen && eyesOpen) {
        _eyesOpenSeen = true;
        _livenessInstruction = 'Now close your eyes briefly';
        _livenessDebug =
            'Eyes open: L=${leftProb?.toStringAsFixed(2) ?? '-'} R=${rightProb?.toStringAsFixed(2) ?? '-'}';
        updated = true;
      } else if (_eyesOpenSeen && !_eyesClosedSeen && eyesClosed) {
        _eyesClosedSeen = true;
        _livenessInstruction = 'Great, open your eyes again';
        _livenessDebug =
            'Eyes closed: L=${leftProb?.toStringAsFixed(2) ?? '-'} R=${rightProb?.toStringAsFixed(2) ?? '-'}';
        updated = true;
      } else if (_eyesOpenSeen && _eyesClosedSeen && eyesOpen) {
        _blinkDetected = true;
        _livenessInstruction = 'Blink detected. Turn your head left or right';
        _livenessDebug =
            'Blink detected. L=${leftProb?.toStringAsFixed(2) ?? '-'} R=${rightProb?.toStringAsFixed(2) ?? '-'}';
        updated = true;
      }
    }

    // Head turn after blink: yaw < -15 (left) or > +15 (right).
    if (_blinkDetected && !_headTurnDetected) {
      final yaw = face.headEulerAngleY;
      if (yaw != null && (yaw < -15 || yaw > 15)) {
        _headTurnDetected = true;
        _livenessPassed = true;
        _livenessInstruction = 'Liveness verified';
        _livenessDebug = 'Head turn detected (yaw=${yaw.toStringAsFixed(1)}°)';
        updated = true;
      }
    }

    if (updated && mounted) {
      setState(() {
        _status = _livenessInstruction;
      });
    }
  }

  Future<void> _init() async {
    await _faceRecognitionService.initialize();
    await _loadRegisteredPersons();
    await _initCamera();
    if (!mounted) return;
    setState(() => _status = 'Position your face in the frame');
  }

  Future<void> _loadRegisteredPersons() async {
    try {
      final persons = await DatabaseService().getAllPersons();
      if (!mounted) return;
      setState(() {
        _registeredPersons = persons;
        if (persons.isNotEmpty) {
          final emb = persons.first.faceEmbedding;
          _regEmbeddingLen = emb.length;
          _regEmbeddingNorm = _faceRecognitionService.embeddingNorm(emb);
          _regEmbeddingValid = _faceRecognitionService.isValidEmbedding(emb);
          if (persons.length >= 2) {
            _firstTwoRegSimilarity = _faceRecognitionService
                .calculateSimilarity(
                  persons[0].faceEmbedding,
                  persons[1].faceEmbedding,
                );
          } else {
            _firstTwoRegSimilarity = 0.0;
          }
        } else {
          _regEmbeddingLen = 0;
          _regEmbeddingNorm = 0.0;
          _regEmbeddingValid = false;
          _firstTwoRegSimilarity = 0.0;
        }
      });
    } catch (e) {
      debugPrint('Error loading persons: $e');
    }
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      debugPrint('Available cameras: ${_cameras.length}');

      final front = _cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras.first,
      );

      debugPrint(
        'Using camera: ${front.name}, direction: ${front.lensDirection}',
      );

      final controller = CameraController(
        front,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: Platform.isAndroid
            ? ImageFormatGroup.nv21
            : ImageFormatGroup.bgra8888,
      );

      await controller.initialize();
      debugPrint('Camera initialized: ${controller.value.previewSize}');

      // Add a small delay before starting image stream
      await Future.delayed(const Duration(milliseconds: 1000));

      await controller.startImageStream(_processCameraImage);
      debugPrint('Image stream started');

      if (!mounted) return;
      setState(() {
        _cameraController = controller;
        _status = 'Camera ready - position your face in the frame';
      });
    } catch (e) {
      debugPrint('Camera init error: $e');
      if (!mounted) return;
      setState(() => _status = 'Camera error: $e');
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isStreamBusy ||
        _attendanceMarked ||
        _cameraController == null ||
        !_cameraController!.value.isStreamingImages) {
      return;
    }

    final now = DateTime.now();
    if (_lastRecognitionTime != null &&
        now.difference(_lastRecognitionTime!).inMilliseconds < 250) {
      return; // Liveness needs faster updates to catch blinks/head turns
    }

    _isStreamBusy = true;
    _lastRecognitionTime = now;

    try {
      final inputImage = MlKitInputImage.fromCameraImage(
        image,
        _cameraController!,
      );
      if (inputImage == null) {
        debugPrint('Failed to create InputImage from camera frame');
        return;
      }

      final faces = await _faceDetector.processImage(inputImage);

      // Avoid noisy per-frame logs; this screen processes continuously.

      if (faces.isEmpty) {
        if (mounted) {
          setState(() {
            _currentBoxes = [];
            _status =
                'No face detected - please position your face in the frame';
            _recognizedPerson = '';
            _currentRecognizedPerson = null;
            _currentConfidence = 0.0;
          });
        }
        _resetLivenessProgress();
        return;
      }

      Face targetFace = faces.first;
      _currentBoxes = faces.map((f) => f.boundingBox).toList();

      if (faces.length > 1) {
        // Some devices produce occasional tiny false detections.
        // If the largest face is much bigger than the next one, treat it as noise
        // but still keep processing that face for liveness.
        final sorted = [...faces]
          ..sort(
            (a, b) => (b.boundingBox.width * b.boundingBox.height).compareTo(
              a.boundingBox.width * a.boundingBox.height,
            ),
          );
        final a1 = sorted[0].boundingBox.width * sorted[0].boundingBox.height;
        final a2 = sorted[1].boundingBox.width * sorted[1].boundingBox.height;
        if (a2 <= a1 * 0.35) {
          targetFace = sorted[0];
          _currentBoxes = [sorted[0].boundingBox];
        } else {
          if (mounted) {
            setState(
              () => _status =
                  'Multiple faces detected - please ensure only one person is visible',
            );
          }
          _resetLivenessProgress();
          return;
        }
      }

      _updateLiveness(targetFace);

      if (!_livenessPassed && mounted) {
        setState(() {
          _status = _livenessInstruction;
          _recognizedPerson = '';
          _currentRecognizedPerson = null;
          _currentConfidence = 0.0;
        });
      }

      if (_livenessPassed && mounted) {
        setState(() {
          _status = 'Liveness verified - tap "Test Face Detection" to scan';
        });
      }
    } catch (e) {
      debugPrint('Frame processing error: $e');
      if (mounted) {
        setState(() => _status = 'Error processing camera: $e');
      }
    } finally {
      _isStreamBusy = false;
    }
  }

  Future<void> _recognizeFromStill() async {
    if (_cameraController == null || _attendanceMarked) return;
    if (_isCapturingStill) return;
    if (!_livenessPassed) {
      if (mounted) {
        setState(() {
          _status = 'Complete liveness first: blink, then turn your head';
        });
      }
      return;
    }

    _isCapturingStill = true;
    try {
      if (mounted) {
        setState(() => _status = 'Hold still...');
      }

      // Stop stream before taking a photo.
      try {
        await _cameraController!.stopImageStream();
      } catch (_) {}

      final XFile file = await _cameraController!.takePicture();

      final bytes = await file.readAsBytes();
      final decodedRaw = img.decodeImage(bytes);
      final decoded = decodedRaw == null
          ? null
          : img.bakeOrientation(decodedRaw);
      if (decoded == null) {
        if (mounted) {
          setState(() => _status = 'Failed to process captured image');
        }
        return;
      }

      // Run ML Kit on the same (orientation-baked) pixels we will crop from.
      // This avoids EXIF rotation mismatches.
      final tmpDir = await getTemporaryDirectory();
      final bakedPath = path.join(
        tmpDir.path,
        'baked_attendance_${DateTime.now().millisecondsSinceEpoch}.jpg',
      );
      await File(bakedPath).writeAsBytes(img.encodeJpg(decoded));

      List<Face> faces = const [];
      try {
        final bakedInput = InputImage.fromFilePath(bakedPath);
        faces = await _stillFaceDetector.processImage(bakedInput);
      } finally {
        try {
          await File(bakedPath).delete();
        } catch (_) {}
      }

      if (faces.isEmpty) {
        if (mounted) {
          setState(() {
            _status = 'No face detected - try again';
            _recognizedPerson = '';
            _currentRecognizedPerson = null;
            _currentBoxes = [];
          });
        }
        return;
      }

      // Pick the largest face to avoid false multi-face noise.
      Face best = faces.first;
      double bestArea = best.boundingBox.width * best.boundingBox.height;
      for (final f in faces.skip(1)) {
        final area = f.boundingBox.width * f.boundingBox.height;
        if (area > bestArea) {
          best = f;
          bestArea = area;
        }
      }

      final leftEye = best.landmarks[FaceLandmarkType.leftEye]?.position;
      final rightEye = best.landmarks[FaceLandmarkType.rightEye]?.position;
      final croppedFace = _faceRecognitionService.cropAlignFace(
        decoded,
        best.boundingBox,
        leftEye: leftEye == null
            ? null
            : Offset(leftEye.x.toDouble(), leftEye.y.toDouble()),
        rightEye: rightEye == null
            ? null
            : Offset(rightEye.x.toDouble(), rightEye.y.toDouble()),
      );
      if (croppedFace == null) {
        if (mounted) {
          setState(() => _status = 'Failed to crop face - try again');
        }
        return;
      }

      final embeddingA = await _faceRecognitionService.extractFaceEmbedding(
        croppedFace,
      );
      final flipped = img.flipHorizontal(croppedFace);
      final embeddingB = await _faceRecognitionService.extractFaceEmbedding(
        flipped,
      );

      if (_registeredPersons.isEmpty) {
        if (mounted) {
          setState(() {
            _status = 'No registered faces found - please register first';
            _recognizedPerson = '';
            _currentRecognizedPerson = null;
            _currentConfidence = 0.0;
            _currentBoxes = [best.boundingBox];
          });
        }
        return;
      }

      // Use the same strategy as registration: combine original+flipped to
      // reduce front-camera mirroring differences.
      final combinedQuery = _faceRecognitionService.combineEmbeddings(
        embeddingA,
        embeddingB,
      );

      // Debug validity/norm on the primary embedding.
      _curEmbeddingNorm = _faceRecognitionService.embeddingNorm(embeddingA);
      _curEmbeddingValid = _faceRecognitionService.isValidEmbedding(embeddingA);

      // If embeddings are invalid/near-zero, matching will always fail.
      if (!_curEmbeddingValid ||
          !_curEmbeddingNorm.isFinite ||
          _curEmbeddingNorm < 0.1) {
        if (mounted) {
          setState(() {
            _status =
                'Face embedding invalid (model mismatch). Please re-register after updating the model.';
            _recognizedPerson = 'Unknown Person';
            _currentRecognizedPerson = null;
            _currentConfidence = 0.0;
            _currentBoxes = [best.boundingBox];
          });
        }
        return;
      }

      // Practical threshold for unaligned MobileFaceNet crops.
      const threshold = 0.35;

      // Match using the combined embedding (same as stored during registration).
      double bestSim = -1.0;
      Person? bestPerson;
      int bestPersonSamples = 0;
      for (final p in _registeredPersons) {
        double bestForPerson = -1.0;
        for (final sample in p.embeddingsForMatching) {
          final s = _faceRecognitionService.calculateSimilarity(
            combinedQuery,
            sample,
          );
          if (s > bestForPerson) bestForPerson = s;
        }
        if (bestForPerson > bestSim) {
          bestSim = bestForPerson;
          bestPerson = p;
          bestPersonSamples = p.embeddingsForMatching.length;
        }
      }
      _lastBestSimilarity = bestSim.isFinite ? bestSim : 0.0;

      final recognizedPerson =
          (bestPerson != null && bestSim.isFinite && bestSim >= threshold)
          ? bestPerson
          : null;

      if (recognizedPerson != null) {
        final confidence = bestSim;
        if (mounted) {
          setState(() {
            _status = 'Face recognized! Tap "Mark Attendance" to confirm';
            _recognizedPerson = recognizedPerson.name;
            _currentRecognizedPerson = recognizedPerson;
            _currentConfidence = confidence;
            _currentBoxes = [best.boundingBox];
          });
        }
      } else {
        if (mounted) {
          final bestName = bestPerson?.name ?? 'None';
          setState(() {
            _status =
                'Face detected but not recognized. Best match: $bestName (${_lastBestSimilarity.toStringAsFixed(3)}), threshold: ${threshold.toStringAsFixed(2)}, samples: $bestPersonSamples';
            _recognizedPerson = 'Unknown Person';
            _currentRecognizedPerson = null;
            _currentConfidence = 0.0;
            _currentBoxes = [best.boundingBox];
          });
        }
      }
    } catch (e) {
      debugPrint('Face recognition (still) error: $e');
      if (mounted) {
        setState(() => _status = 'Error recognizing face: $e');
      }
    } finally {
      // Restart stream unless attendance is already marked.
      if (!(_attendanceMarked) &&
          (_cameraController?.value.isInitialized ?? false)) {
        try {
          await _cameraController!.startImageStream(_processCameraImage);
        } catch (_) {}
      }
      _isCapturingStill = false;
    }
  }

  Future<void> _testFaceDetection() async {
    if (_cameraController == null || !_cameraController!.value.isInitialized) {
      return;
    }

    if (_isCapturingStill || _attendanceMarked) {
      return;
    }

    if (!_livenessPassed) {
      if (mounted) {
        setState(() {
          _status = 'Please finish liveness first: blink, then turn your head';
        });
      }
      return;
    }

    setState(() {
      _isProcessing = true;
      _status = 'Scanning...';
    });

    try {
      await _recognizeFromStill();
    } catch (e) {
      debugPrint('Test face detection error: $e');
      if (mounted) {
        setState(() => _status = 'Test failed: $e');
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Test failed: $e'),
            backgroundColor: Colors.red,
          ),
        );
      }

      // _recognizeFromStill attempts to restart the stream in its finally.
    } finally {
      setState(() => _isProcessing = false);
    }
  }

  Future<void> _markAttendance() async {
    if (_currentRecognizedPerson == null) return;
    if (!_livenessPassed) {
      if (mounted) {
        setState(() {
          _status = 'Liveness required before marking attendance';
        });
      }
      return;
    }

    setState(() {
      _isProcessing = true;
      _status = 'Marking attendance...';
    });

    try {
      final attendanceRecord = AttendanceRecord(
        personId: _currentRecognizedPerson!.id!,
        personName: _currentRecognizedPerson!.name,
        timestamp: DateTime.now(),
        status: 'present',
        confidence: _currentConfidence,
      );

      await DatabaseService().insertAttendanceRecord(attendanceRecord);

      setState(() {
        _attendanceMarked = true;
        _status =
            'Attendance marked successfully for ${_currentRecognizedPerson!.name}!';
      });

      // Stop camera stream
      await _cameraController?.stopImageStream();

      // Show success dialog
      if (mounted) {
        showDialog(
          context: context,
          barrierDismissible: false,
          builder: (context) => AlertDialog(
            icon: const Icon(Icons.check_circle, color: Colors.green, size: 64),
            title: const Text('Attendance Marked!'),
            content: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(
                  'Welcome, ${_currentRecognizedPerson!.name}!',
                  style: const TextStyle(
                    fontSize: 18,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: 8),
                Text(
                  'Confidence: ${(_currentConfidence * 100).toStringAsFixed(1)}%',
                ),
                const SizedBox(height: 8),
                Text('Time: ${DateTime.now().toString().substring(0, 19)}'),
              ],
            ),
            actions: [
              TextButton(
                onPressed: () {
                  Navigator.pop(context); // Close dialog
                  Navigator.pop(context, true); // Return to main screen
                },
                child: const Text('OK'),
              ),
            ],
          ),
        );
      }
    } catch (e) {
      setState(() {
        _status = 'Error marking attendance: $e';
        _isProcessing = false;
      });

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Error marking attendance: $e'),
            backgroundColor: Colors.red,
          ),
        );
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Take Attendance'),
        centerTitle: true,
        backgroundColor: Colors.teal,
        foregroundColor: Colors.white,
      ),
      body: SafeArea(
        child: Column(
          children: [
            // Camera preview - maximized to match home screen
            Expanded(
              flex: 3,
              child: Container(
                margin: const EdgeInsets.all(16),
                decoration: BoxDecoration(
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: Colors.grey.shade300, width: 2),
                ),
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(14),
                  child: Stack(
                    children: [
                      if (_cameraController?.value.isInitialized ?? false)
                        CameraPreview(_cameraController!)
                      else
                        const Center(child: CircularProgressIndicator()),

                      // Face boxes overlay
                      if (_currentBoxes.isNotEmpty)
                        CustomPaint(
                          painter: FaceBoxPainter(
                            rects: _currentBoxes,
                            isRecognized: _currentRecognizedPerson != null,
                            imageSize: _cameraController?.value.previewSize,
                            rotation: _cameraController == null
                                ? null
                                : MlKitInputImage.rotationFor(
                                    _cameraController!,
                                  ),
                            isFrontCamera:
                                _cameraController?.description.lensDirection ==
                                CameraLensDirection.front,
                          ),
                        ),

                      // Status overlay at bottom
                      Positioned(
                        left: 16,
                        right: 16,
                        bottom: 16,
                        child: StatusCard(
                          status: _status,
                          recognizedPerson: _recognizedPerson,
                          confidence: _currentConfidence,
                          loading: _isProcessing,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),

            // Action buttons
            Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                children: [
                  // Mark Attendance Button
                  SizedBox(
                    width: double.infinity,
                    height: 56,
                    child: ElevatedButton.icon(
                      onPressed:
                          _currentRecognizedPerson != null &&
                              !_attendanceMarked &&
                              !_isProcessing &&
                              _livenessPassed
                          ? _markAttendance
                          : null,
                      icon: _isProcessing
                          ? const SizedBox(
                              width: 20,
                              height: 20,
                              child: CircularProgressIndicator(
                                strokeWidth: 2,
                                color: Colors.white,
                              ),
                            )
                          : const Icon(Icons.how_to_reg, size: 28),
                      label: Text(
                        _attendanceMarked
                            ? 'Attendance Marked!'
                            : _isProcessing
                            ? 'Processing...'
                            : 'Mark Attendance',
                        style: const TextStyle(
                          fontSize: 18,
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: _attendanceMarked
                            ? Colors.green
                            : Colors.teal,
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                    ),
                  ),

                  const SizedBox(height: 12),

                  // Test Face Detection Button
                  SizedBox(
                    width: double.infinity,
                    height: 48,
                    child: ElevatedButton.icon(
                      onPressed: _cameraController?.value.isInitialized ?? false
                          ? (_livenessPassed ? _testFaceDetection : null)
                          : null,
                      icon: const Icon(Icons.face_retouching_natural),
                      label: const Text('Test Face Detection'),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: Colors.orange,
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                    ),
                  ),

                  // Cancel Button
                  SizedBox(
                    width: double.infinity,
                    height: 48,
                    child: OutlinedButton.icon(
                      onPressed: () => Navigator.pop(context),
                      icon: const Icon(Icons.cancel),
                      label: const Text('Cancel'),
                      style: OutlinedButton.styleFrom(
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                    ),
                  ),

                  const SizedBox(height: 8),

                  // Debug info
                  Container(
                    width: double.infinity,
                    padding: const EdgeInsets.all(8),
                    decoration: BoxDecoration(
                      color: Colors.grey.shade100,
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Column(
                      children: [
                        Text(
                          'Debug Info:',
                          style: TextStyle(
                            fontSize: 12,
                            fontWeight: FontWeight.bold,
                          ),
                        ),
                        Text(
                          'Registered: ${_registeredPersons.length} people',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Camera: ${_cameraController?.value.isInitialized ?? false ? "Ready" : "Not Ready"}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Processing: ${_isProcessing ? "Yes" : "No"}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Model: ${_faceRecognitionService.isModelLoaded ? "Loaded" : "NOT loaded"}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Model IO: ${_faceRecognitionService.modelInfo}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Preprocess: ${_faceRecognitionService.lastPreprocess}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Emb stats: ${_faceRecognitionService.lastEmbeddingStats}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Best similarity: ${_lastBestSimilarity.toStringAsFixed(3)}',
                          style: TextStyle(fontSize: 10),
                        ),
                        Text(
                          'Reg emb: len=$_regEmbeddingLen valid=${_regEmbeddingValid ? "Y" : "N"} norm=${_regEmbeddingNorm.isFinite ? _regEmbeddingNorm.toStringAsFixed(2) : "NaN"}',
                          style: TextStyle(fontSize: 10),
                        ),
                        if (_registeredPersons.length >= 2)
                          Text(
                            'Reg[0] vs Reg[1] sim: ${_firstTwoRegSimilarity.toStringAsFixed(3)}',
                            style: TextStyle(fontSize: 10),
                          ),
                        Text(
                          'Cur emb: valid=${_curEmbeddingValid ? "Y" : "N"} norm=${_curEmbeddingNorm.isFinite ? _curEmbeddingNorm.toStringAsFixed(2) : "NaN"}',
                          style: TextStyle(fontSize: 10),
                        ),
                        if (_livenessDebug.isNotEmpty)
                          Text(
                            'Liveness: $_livenessDebug',
                            style: TextStyle(fontSize: 10),
                          ),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
