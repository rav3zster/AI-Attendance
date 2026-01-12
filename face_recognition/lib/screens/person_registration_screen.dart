import 'dart:io';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import 'package:path/path.dart' as path;
import '../models/person.dart';
import '../services/database_service.dart';
import '../services/face_recognition_service.dart';
import '../utils/mlkit_input_image.dart';
import '../widgets/camera_preview_widget.dart';

class PersonRegistrationScreen extends StatefulWidget {
  const PersonRegistrationScreen({super.key});

  @override
  State<PersonRegistrationScreen> createState() =>
      _PersonRegistrationScreenState();
}

class _PersonRegistrationScreenState extends State<PersonRegistrationScreen> {
  final _nameController = TextEditingController();
  final _emailController = TextEditingController();
  final _faceDetector = FaceDetector(
    options: FaceDetectorOptions(
      performanceMode: FaceDetectorMode.accurate,
      enableContours: false,
      enableClassification: false,
      enableLandmarks: true,
    ),
  );

  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  bool _isProcessing = false;
  String _status = 'Position your face in the frame';
  List<Rect> _faceBoxes = [];
  bool _isStreamProcessing = false;
  DateTime? _lastStreamTime;
  img.Image? _capturedFaceImage;
  List<double>? _faceEmbedding;
  List<List<double>>? _faceEmbeddings;
  final ImagePicker _imagePicker = ImagePicker();

  Future<void> _showError(String title, Object error) async {
    if (!mounted) return;
    await showDialog<void>(
      context: context,
      builder: (context) {
        return AlertDialog(
          title: Text(title),
          content: SingleChildScrollView(child: Text(error.toString())),
          actions: [
            TextButton(
              onPressed: () => Navigator.of(context).pop(),
              child: const Text('OK'),
            ),
          ],
        );
      },
    );
  }

  Future<void> _processPickedImageFile(String imagePath) async {
    setState(() {
      _isProcessing = true;
      _status = 'Processing image...';
      _faceBoxes = [];
    });

    try {
      final bytes = await File(imagePath).readAsBytes();
      final decoded = img.decodeImage(bytes);
      final baked = decoded == null ? null : img.bakeOrientation(decoded);
      if (baked == null) {
        setState(() => _status = 'Could not decode image.');
        return;
      }

      // Detect on baked pixels so bounding boxes match our crop coordinates.
      final tmpDir = await getTemporaryDirectory();
      final bakedPath = path.join(
        tmpDir.path,
        'baked_gallery_${DateTime.now().millisecondsSinceEpoch}.jpg',
      );
      await File(bakedPath).writeAsBytes(img.encodeJpg(baked));

      List<Face> faces = const [];
      try {
        final inputImage = InputImage.fromFilePath(bakedPath);
        faces = await _faceDetector.processImage(inputImage);
      } finally {
        try {
          await File(bakedPath).delete();
        } catch (_) {}
      }

      if (faces.isEmpty) {
        setState(() {
          _status = 'No face found in selected image.';
          _faceBoxes = [];
        });
        return;
      }

      // Pick largest face.
      Face best = faces.first;
      double bestArea = best.boundingBox.width * best.boundingBox.height;
      for (final f in faces.skip(1)) {
        final area = f.boundingBox.width * f.boundingBox.height;
        if (area > bestArea) {
          best = f;
          bestArea = area;
        }
      }

      final faceService = FaceRecognitionService();
      final leftEye = best.landmarks[FaceLandmarkType.leftEye]?.position;
      final rightEye = best.landmarks[FaceLandmarkType.rightEye]?.position;
      final crop = faceService.cropAlignFace(
        baked,
        best.boundingBox,
        leftEye: leftEye == null
            ? null
            : Offset(leftEye.x.toDouble(), leftEye.y.toDouble()),
        rightEye: rightEye == null
            ? null
            : Offset(rightEye.x.toDouble(), rightEye.y.toDouble()),
      );

      if (crop == null) {
        setState(() {
          _status = 'Could not crop face from selected image.';
          _faceBoxes = [];
        });
        return;
      }

      setState(() => _status = 'Extracting embedding...');

      // Combine original + flipped to reduce mirroring differences.
      final embA = await faceService.extractFaceEmbedding(crop);
      final embB = await faceService.extractFaceEmbedding(
        img.flipHorizontal(crop),
      );
      final combined = faceService.combineEmbeddings(embA, embB);
      final norm = faceService.embeddingNorm(combined);
      final valid = faceService.isValidEmbedding(combined);
      if (!valid || !norm.isFinite || norm < 0.1) {
        setState(() {
          _status = 'Face found, but embedding was invalid. Try another image.';
          _faceBoxes = [];
        });
        await _showError(
          'Embedding invalid',
          'Model: ${faceService.modelInfo}\n'
              'Preprocess: ${faceService.lastPreprocess}\n'
              'Embedding: ${faceService.lastEmbeddingStats}\n'
              'Normalized norm: ${norm.isFinite ? norm.toStringAsFixed(6) : 'NaN'}',
        );
        return;
      }

      setState(() {
        _capturedFaceImage = crop;
        _faceEmbeddings = [combined];
        _faceEmbedding = combined;
        _status = 'Face captured from gallery! Please enter your details.';
        _faceBoxes = [best.boundingBox];
      });
    } catch (e) {
      setState(() => _status = 'Error processing image.');
      await _showError('Registration image error', e);
    } finally {
      if (mounted) {
        setState(() => _isProcessing = false);
      }
    }
  }

  Future<void> _pickFromGallery() async {
    if (_isProcessing) return;
    try {
      final XFile? picked = await _imagePicker.pickImage(
        source: ImageSource.gallery,
        imageQuality: 95,
      );
      if (picked == null) return;
      await _processPickedImageFile(picked.path);
    } catch (e) {
      await _showError('Gallery pick failed', e);
    }
  }

  @override
  void initState() {
    super.initState();
    _initCamera();
  }

  @override
  void dispose() {
    _nameController.dispose();
    _emailController.dispose();
    _cameraController?.dispose();
    _faceDetector.close();
    super.dispose();
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      final front = _cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras.first,
      );

      _cameraController = CameraController(
        front,
        ResolutionPreset.medium,
        enableAudio: false,
      );

      await _cameraController!.initialize();
      // Start a light-weight image stream so we can show live face boxes.
      await _cameraController!.startImageStream(_processCameraImage);
      if (mounted) setState(() {});
    } catch (e) {
      setState(() => _status = 'Camera error: $e');
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_cameraController == null || _isProcessing || _isStreamProcessing) {
      return;
    }

    final now = DateTime.now();
    if (_lastStreamTime != null &&
        now.difference(_lastStreamTime!).inMilliseconds < 450) {
      return;
    }
    _lastStreamTime = now;
    _isStreamProcessing = true;

    try {
      final inputImage = MlKitInputImage.fromCameraImage(
        image,
        _cameraController!,
      );
      if (inputImage == null) return;

      final faces = await _faceDetector.processImage(inputImage);
      if (!mounted) return;

      if (faces.isEmpty) {
        setState(() {
          _faceBoxes = [];
          if (_capturedFaceImage == null) {
            _status = 'No face detected - position your face in the frame';
          }
        });
        return;
      }

      setState(() {
        _faceBoxes = faces.map((f) => f.boundingBox).toList();
        if (_capturedFaceImage == null) {
          _status = faces.length == 1
              ? 'Face detected - tap "Capture Face"'
              : 'Multiple faces detected - show only one face';
        }
      });
    } catch (_) {
      // Ignore intermittent stream errors.
    } finally {
      _isStreamProcessing = false;
    }
  }

  Future<void> _captureFace() async {
    if (_cameraController == null || _isProcessing) return;

    setState(() {
      _isProcessing = true;
      _status = 'Capturing face...';
    });

    try {
      // Stop the stream before taking a photo for stability.
      try {
        await _cameraController!.stopImageStream();
      } catch (_) {}

      // Single capture flow (requested): take one picture, detect largest face,
      // crop/align, then compute one embedding.
      setState(() {
        _status = 'Capturing photo...';
      });

      final faceService = FaceRecognitionService();
      final tmpDir = await getTemporaryDirectory();

      final XFile imageFile = await _cameraController!.takePicture();
      final bytes = await imageFile.readAsBytes();
      final decoded = img.decodeImage(bytes);
      final baked = decoded == null ? null : img.bakeOrientation(decoded);
      if (baked == null) {
        setState(() {
          _status = 'Could not read captured image. Please try again.';
          _faceBoxes = [];
        });
        return;
      }

      final bakedPath = path.join(
        tmpDir.path,
        'baked_face_${DateTime.now().millisecondsSinceEpoch}.jpg',
      );
      await File(bakedPath).writeAsBytes(img.encodeJpg(baked));

      List<Face> faces = const [];
      try {
        final inputImage = InputImage.fromFilePath(bakedPath);
        faces = await _faceDetector.processImage(inputImage);
      } finally {
        try {
          await File(bakedPath).delete();
        } catch (_) {}
      }

      if (faces.isEmpty) {
        setState(() {
          _status = 'No face detected. Please try again.';
          _faceBoxes = [];
        });
        return;
      }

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
      final crop = faceService.cropAlignFace(
        baked,
        best.boundingBox,
        leftEye: leftEye == null
            ? null
            : Offset(leftEye.x.toDouble(), leftEye.y.toDouble()),
        rightEye: rightEye == null
            ? null
            : Offset(rightEye.x.toDouble(), rightEye.y.toDouble()),
      );
      if (crop == null) {
        setState(() {
          _status = 'Could not crop face. Please try again.';
          _faceBoxes = [];
        });
        return;
      }

      // Combine original + flipped to reduce front-camera mirroring differences.
      final embA = await faceService.extractFaceEmbedding(crop);
      final embB = await faceService.extractFaceEmbedding(
        img.flipHorizontal(crop),
      );
      final combined = faceService.combineEmbeddings(embA, embB);
      final norm = faceService.embeddingNorm(combined);
      final valid = faceService.isValidEmbedding(combined);
      if (!valid || !norm.isFinite || norm < 0.1) {
        setState(() {
          _status =
              'Face captured but embedding was invalid. Please try again.';
          _faceBoxes = [];
        });
        await _showError(
          'Embedding invalid',
          'Model: ${faceService.modelInfo}\n'
              'Preprocess: ${faceService.lastPreprocess}\n'
              'Embedding: ${faceService.lastEmbeddingStats}\n'
              'Normalized norm: ${norm.isFinite ? norm.toStringAsFixed(6) : 'NaN'}',
        );
        return;
      }

      setState(() {
        _capturedFaceImage = crop;
        _faceEmbeddings = [combined];
        _faceEmbedding = combined;
        _status = 'Face captured! Please enter your details.';
        _faceBoxes = [best.boundingBox];
      });
    } catch (e) {
      setState(() => _status = 'Error capturing face.');
      await _showError('Capture face error', e);
    } finally {
      if (mounted) {
        setState(() => _isProcessing = false);
      }

      // Ensure the preview boxes keep updating and the user can retry captures.
      try {
        if (_cameraController != null &&
            _cameraController!.value.isInitialized &&
            !_cameraController!.value.isStreamingImages) {
          await _cameraController!.startImageStream(_processCameraImage);
        }
      } catch (_) {}
    }
  }

  Future<void> _registerPerson() async {
    if (_nameController.text.trim().isEmpty ||
        _emailController.text.trim().isEmpty ||
        _faceEmbedding == null ||
        _faceEmbeddings == null ||
        _faceEmbeddings!.isEmpty ||
        _capturedFaceImage == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(
          content: Text('Please fill all fields and capture your face'),
        ),
      );
      return;
    }

    setState(() => _isProcessing = true);

    try {
      // Save face image to local storage
      final appDir = await getApplicationDocumentsDirectory();
      final imageDir = Directory(path.join(appDir.path, 'face_images'));
      if (!await imageDir.exists()) {
        await imageDir.create(recursive: true);
      }

      final imagePath = path.join(
        imageDir.path,
        '${DateTime.now().millisecondsSinceEpoch}.jpg',
      );
      final imageBytes = img.encodeJpg(_capturedFaceImage!);
      await File(imagePath).writeAsBytes(imageBytes);

      // Create person object
      final person = Person(
        name: _nameController.text.trim(),
        email: _emailController.text.trim(),
        faceEmbedding: _faceEmbedding!,
        faceEmbeddings: _faceEmbeddings,
        imagePath: imagePath,
        createdAt: DateTime.now(),
      );

      // Save to database
      await DatabaseService().insertPerson(person);

      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          const SnackBar(content: Text('Person registered successfully!')),
        );
        Navigator.pop(context, true);
      }
    } catch (e) {
      if (mounted) {
        ScaffoldMessenger.of(
          context,
        ).showSnackBar(SnackBar(content: Text('Registration failed: $e')));
      }
    } finally {
      setState(() => _isProcessing = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Register Person'), centerTitle: true),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Camera preview
            SizedBox(
              height: 300,
              child: CameraPreviewWidget(
                cameraController: _cameraController,
                faceBoxes: _faceBoxes,
                isRecognized: _capturedFaceImage != null,
              ),
            ),

            const SizedBox(height: 16),

            // Status
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Colors.blue.shade50,
                borderRadius: BorderRadius.circular(8),
              ),
              child: Text(
                _status,
                textAlign: TextAlign.center,
                style: const TextStyle(fontWeight: FontWeight.w500),
              ),
            ),

            const SizedBox(height: 16),

            // Capture button
            ElevatedButton.icon(
              onPressed: _isProcessing ? null : _captureFace,
              icon: _isProcessing
                  ? const SizedBox(
                      width: 20,
                      height: 20,
                      child: CircularProgressIndicator(strokeWidth: 2),
                    )
                  : const Icon(Icons.camera_alt),
              label: Text(_isProcessing ? 'Processing...' : 'Capture Face'),
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.all(16),
              ),
            ),

            const SizedBox(height: 12),

            // Gallery upload button
            ElevatedButton.icon(
              onPressed: _isProcessing ? null : _pickFromGallery,
              icon: const Icon(Icons.photo_library),
              label: const Text('Upload from Gallery'),
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.all(16),
              ),
            ),

            const SizedBox(height: 24),

            // Form fields
            TextField(
              controller: _nameController,
              decoration: const InputDecoration(
                labelText: 'Full Name',
                border: OutlineInputBorder(),
                prefixIcon: Icon(Icons.person),
              ),
            ),

            const SizedBox(height: 16),

            TextField(
              controller: _emailController,
              decoration: const InputDecoration(
                labelText: 'Email',
                border: OutlineInputBorder(),
                prefixIcon: Icon(Icons.email),
              ),
              keyboardType: TextInputType.emailAddress,
            ),

            const SizedBox(height: 24),

            // Register button
            ElevatedButton.icon(
              onPressed: _isProcessing || _faceEmbedding == null
                  ? null
                  : _registerPerson,
              icon: const Icon(Icons.person_add),
              label: const Text('Register Person'),
              style: ElevatedButton.styleFrom(
                padding: const EdgeInsets.all(16),
                backgroundColor: Colors.green,
                foregroundColor: Colors.white,
              ),
            ),
          ],
        ),
      ),
    );
  }
}
