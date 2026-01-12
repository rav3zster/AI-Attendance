import 'dart:async';
import 'dart:typed_data';
import 'dart:math';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_face_detection/google_mlkit_face_detection.dart';

import 'models/person.dart';
import 'models/attendance_record.dart';
import 'services/database_service.dart';
import 'services/face_recognition_service.dart';
import 'screens/person_registration_screen.dart';
import 'screens/attendance_history_screen.dart';
import 'screens/registered_persons_screen.dart';
import 'screens/take_attendance_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const FaceAttendanceApp());
}

class FaceAttendanceApp extends StatelessWidget {
  const FaceAttendanceApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Face Recognition Attendance',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorScheme: ColorScheme.fromSeed(seedColor: Colors.teal),
        useMaterial3: true,
      ),
      home: const FaceAttendancePage(),
    );
  }
}

class FaceAttendancePage extends StatefulWidget {
  const FaceAttendancePage({super.key});

  @override
  State<FaceAttendancePage> createState() => _FaceAttendancePageState();
}

class _FaceAttendancePageState extends State<FaceAttendancePage> {
  late final FaceDetector _faceDetector;
  late final FaceRecognitionService _faceRecognitionService;

  CameraController? _cameraController;
  List<CameraDescription> _cameras = [];
  List<AttendanceRecord> _recentAttendance = [];
  List<Person> _registeredPersons = [];
  List<Rect> _currentBoxes = [];
  String _status = 'Initializing...';
  String _recognizedPerson = '';
  bool _isProcessing = false;
  DateTime? _lastRecognitionTime;
  final Map<int, DateTime> _lastAttendanceTime = {};

  @override
  void initState() {
    super.initState();
    _faceDetector = FaceDetector(
      options: FaceDetectorOptions(
        performanceMode: FaceDetectorMode.fast,
        enableContours: false,
        enableClassification: false,
      ),
    );
    _faceRecognitionService = FaceRecognitionService();
    unawaited(_init());
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _faceDetector.close();
    super.dispose();
  }

  Future<void> _init() async {
    await _faceRecognitionService.initialize();
    await _loadRegisteredPersons();
    await _loadRecentAttendance();
    await _initCamera();
    if (!mounted) return;
    setState(() => _status = 'Ready for face recognition');
  }

  Future<void> _loadRegisteredPersons() async {
    try {
      final persons = await DatabaseService().getAllPersons();
      setState(() => _registeredPersons = persons);
    } catch (e) {
      debugPrint('Error loading persons: $e');
    }
  }

  Future<void> _loadRecentAttendance() async {
    try {
      final records = await DatabaseService().getAttendanceRecords(limit: 10);
      setState(() => _recentAttendance = records);
    } catch (e) {
      debugPrint('Error loading attendance: $e');
    }
  }

  Future<void> _restartCamera() async {
    try {
      _cameraController?.dispose();
    } catch (_) {}
    setState(() {
      _cameraController = null;
      _status = 'Starting camera...';
    });
    await _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      _cameras = await availableCameras();
      final front = _cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.front,
        orElse: () => _cameras.first,
      );
      final controller = CameraController(
        front,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.yuv420,
      );
      await controller.initialize();
      await controller.startImageStream(_processCameraImage);
      if (!mounted) return;
      setState(() => _cameraController = controller);
    } catch (e) {
      debugPrint('Camera init error: $e');
      if (!mounted) return;
      setState(() => _status = 'Camera error: $e');
    }
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isProcessing || _cameraController == null || !_cameraController!.value.isStreamingImages) return;
    
    final now = DateTime.now();
    if (_lastRecognitionTime != null && now.difference(_lastRecognitionTime!).inMilliseconds < 1000) {
      return; // Throttle processing to once per second
    }
    
    _isProcessing = true;
    _lastRecognitionTime = now;

    try {
      final inputImage = _toInputImage(
        image,
        _cameraController!.description.sensorOrientation,
      );
      final faces = await _faceDetector.processImage(inputImage);
      
      if (faces.isEmpty) {
        if (mounted) {
          setState(() {
            _currentBoxes = [];
            _status = 'No face detected';
            _recognizedPerson = '';
          });
        }
        return;
      }

      _currentBoxes = faces.map((f) => f.boundingBox).toList();

      if (faces.length > 1) {
        if (mounted) {
          setState(() => _status = 'Multiple faces detected - please ensure only one person');
        }
        return;
      }

      // Process the first (and only) face
      final face = faces.first;
      await _recognizeFace(image, face);

    } catch (e) {
      debugPrint('Frame processing error: $e');
    } finally {
      _isProcessing = false;
    }
  }

  Future<void> _recognizeFace(CameraImage cameraImage, Face face) async {
    try {
      // Convert camera image to img.Image
      final image = _faceRecognitionService.convertCameraImageToImage(cameraImage);
      
      // Crop face from image
      final croppedFace = _faceRecognitionService.cropFaceFromImage(image, face.boundingBox);
      if (croppedFace == null) return;

      // Extract face embedding
      final faceEmbedding = await _faceRecognitionService.extractFaceEmbedding(croppedFace);
      
      // Recognize face
      final recognizedPerson = _faceRecognitionService.recognizeFace(
        faceEmbedding, 
        _registeredPersons,
        threshold: 0.6, // Lower threshold for demo purposes
      );

      if (recognizedPerson != null) {
        final now = DateTime.now();
        final lastAttendance = _lastAttendanceTime[recognizedPerson.id];
        
        // Only mark attendance if it's been more than 30 seconds since last attendance
        if (lastAttendance == null || now.difference(lastAttendance).inSeconds > 30) {
          await _markAttendance(recognizedPerson, faceEmbedding);
          _lastAttendanceTime[recognizedPerson.id!] = now;
        }

        if (mounted) {
          setState(() {
            _status = 'Welcome, ${recognizedPerson.name}!';
            _recognizedPerson = recognizedPerson.name;
          });
        }
      } else {
        if (mounted) {
          setState(() {
            _status = 'Face detected but not recognized';
            _recognizedPerson = 'Unknown Person';
          });
        }
      }
    } catch (e) {
      debugPrint('Face recognition error: $e');
    }
  }

  Future<void> _markAttendance(Person person, List<double> faceEmbedding) async {
    try {
      // Calculate confidence (similarity with stored embedding)
      final confidence = _faceRecognitionService.calculateSimilarity(
        faceEmbedding, 
        person.faceEmbedding,
      );

      final attendanceRecord = AttendanceRecord(
        personId: person.id!,
        personName: person.name,
        timestamp: DateTime.now(),
        status: 'present',
        confidence: confidence,
      );

      await DatabaseService().insertAttendanceRecord(attendanceRecord);
      await _loadRecentAttendance(); // Refresh the list
      
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text('Attendance marked for ${person.name}'),
            backgroundColor: Colors.green,
            duration: const Duration(seconds: 2),
          ),
        );
      }
    } catch (e) {
      debugPrint('Error marking attendance: $e');
    }
  }

  InputImage _toInputImage(CameraImage image, int rotation) {
    final bytes = _concatenatePlanes(image.planes);
    final imageRotation =
        InputImageRotationValue.fromRawValue(rotation) ??
        InputImageRotation.rotation0deg;
    return InputImage.fromBytes(
      bytes: bytes,
      metadata: InputImageMetadata(
        size: Size(image.width.toDouble(), image.height.toDouble()),
        rotation: imageRotation,
        format: InputImageFormat.yuv_420_888,
        bytesPerRow: image.planes.first.bytesPerRow,
      ),
    );
  }

  Uint8List _concatenatePlanes(List<Plane> planes) {
    final builder = BytesBuilder();
    for (final plane in planes) {
      builder.add(plane.bytes);
    }
    return builder.toBytes();
  }

  String _formatTimestamp(DateTime dateTime) {
    final now = DateTime.now();
    final today = DateTime(now.year, now.month, now.day);
    final recordDate = DateTime(dateTime.year, dateTime.month, dateTime.day);
    
    String dateStr;
    if (recordDate == today) {
      dateStr = 'Today';
    } else if (recordDate == today.subtract(const Duration(days: 1))) {
      dateStr = 'Yesterday';
    } else {
      dateStr = '${dateTime.day}/${dateTime.month}';
    }
    
    final timeStr = '${dateTime.hour.toString().padLeft(2, '0')}:'
                   '${dateTime.minute.toString().padLeft(2, '0')}';
    
    return '$dateStr $timeStr';
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('Face Recognition Attendance'),
        centerTitle: true,
        actions: [
          PopupMenuButton<String>(
            itemBuilder: (context) => [
              const PopupMenuItem<String>(
                value: 'take_attendance',
                child: Row(
                  children: [
                    Icon(Icons.camera_alt, color: Colors.teal),
                    SizedBox(width: 8),
                    Text('Take Attendance', style: TextStyle(fontWeight: FontWeight.bold)),
                  ],
                ),
              ),
              const PopupMenuDivider(),
              const PopupMenuItem<String>(
                value: 'register',
                child: Row(
                  children: [
                    Icon(Icons.person_add),
                    SizedBox(width: 8),
                    Text('Register Person'),
                  ],
                ),
              ),
              const PopupMenuItem<String>(
                value: 'persons',
                child: Row(
                  children: [
                    Icon(Icons.people),
                    SizedBox(width: 8),
                    Text('Registered Persons'),
                  ],
                ),
              ),
              const PopupMenuItem<String>(
                value: 'history',
                child: Row(
                  children: [
                    Icon(Icons.history),
                    SizedBox(width: 8),
                    Text('Attendance History'),
                  ],
                ),
              ),
            ],
            onSelected: (value) async {
              switch (value) {
                case 'take_attendance':
                  final result = await Navigator.push<bool>(
                    context,
                    MaterialPageRoute(builder: (context) => const TakeAttendanceScreen()),
                  );
                  if (result == true) {
                    await _loadRecentAttendance();
                  }
                  break;
                case 'register':
                  final result = await Navigator.push<bool>(
                    context,
                    MaterialPageRoute(builder: (context) => const PersonRegistrationScreen()),
                  );
                  if (result == true) {
                    await _loadRegisteredPersons();
                  }
                  break;
                case 'persons':
                  await Navigator.push(
                    context,
                    MaterialPageRoute(builder: (context) => const RegisteredPersonsScreen()),
                  );
                  await _loadRegisteredPersons();
                  break;
                case 'history':
                  await Navigator.push(
                    context,
                    MaterialPageRoute(builder: (context) => const AttendanceHistoryScreen()),
                  );
                  break;
              }
            },
          ),
        ],
      ),
      body: SafeArea(
        child: Column(
          children: [
            // Camera preview section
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
                      
                      if (_currentBoxes.isNotEmpty)
                        CustomPaint(
                          painter: _BoxesPainter(_currentBoxes),
                          child: Container(),
                        ),
                      
                      // Status overlay
                      Positioned(
                        left: 16,
                        right: 16,
                        bottom: 16,
                        child: _StatusCard(
                          status: _status,
                          recognizedPerson: _recognizedPerson,
                          loading: _isProcessing,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
            
            // Controls section
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Column(
                children: [
                  // Take Attendance Button (Primary Action)
                  SizedBox(
                    width: double.infinity,
                    height: 56,
                    child: ElevatedButton.icon(
                      onPressed: () async {
                        final result = await Navigator.push<bool>(
                          context,
                          MaterialPageRoute(builder: (context) => const TakeAttendanceScreen()),
                        );
                        if (result == true) {
                          await _loadRecentAttendance();
                        }
                      },
                      icon: const Icon(Icons.camera_alt, size: 28),
                      label: const Text(
                        'Take Attendance',
                        style: TextStyle(fontSize: 18, fontWeight: FontWeight.bold),
                      ),
                      style: ElevatedButton.styleFrom(
                        backgroundColor: Colors.teal,
                        foregroundColor: Colors.white,
                        shape: RoundedRectangleBorder(
                          borderRadius: BorderRadius.circular(12),
                        ),
                      ),
                    ),
                  ),
                  
                  const SizedBox(height: 12),
                  
                  // Secondary buttons row
                  Row(
                    children: [
                      Expanded(
                        child: ElevatedButton.icon(
                          onPressed: _restartCamera,
                          icon: const Icon(Icons.videocam),
                          label: const Text('Live View'),
                          style: ElevatedButton.styleFrom(
                            padding: const EdgeInsets.all(12),
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(8),
                            ),
                          ),
                        ),
                      ),
                      const SizedBox(width: 12),
                      Expanded(
                        child: ElevatedButton.icon(
                          onPressed: () async {
                            final result = await Navigator.push<bool>(
                              context,
                              MaterialPageRoute(builder: (context) => const PersonRegistrationScreen()),
                            );
                            if (result == true) {
                              await _loadRegisteredPersons();
                            }
                          },
                          icon: const Icon(Icons.person_add),
                          label: const Text('Register'),
                          style: ElevatedButton.styleFrom(
                            backgroundColor: Colors.green,
                            foregroundColor: Colors.white,
                            padding: const EdgeInsets.all(12),
                            shape: RoundedRectangleBorder(
                              borderRadius: BorderRadius.circular(8),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ),
                ],
              ),
            ),
            
            const SizedBox(height: 16),
            
            // Statistics section
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 16),
              child: Row(
                children: [
                  Expanded(
                    child: _StatCard(
                      title: 'Registered',
                      value: '${_registeredPersons.length}',
                      icon: Icons.people,
                      color: Colors.blue,
                    ),
                  ),
                  const SizedBox(width: 12),
                  Expanded(
                    child: _StatCard(
                      title: 'Today\'s Attendance',
                      value: '${_recentAttendance.where((r) {
                        final today = DateTime.now();
                        final recordDate = r.timestamp;
                        return recordDate.year == today.year &&
                               recordDate.month == today.month &&
                               recordDate.day == today.day;
                      }).length}',
                      icon: Icons.today,
                      color: Colors.green,
                    ),
                  ),
                ],
              ),
            ),
            
            const SizedBox(height: 16),
            
            // Recent attendance section
            Expanded(
              flex: 2,
              child: _RecentAttendanceList(
                records: _recentAttendance,
                formatter: _formatTimestamp,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _StatusCard extends StatelessWidget {
  const _StatusCard({
    required this.status,
    required this.recognizedPerson,
    required this.loading,
  });

  final String status;
  final String recognizedPerson;
  final bool loading;

  @override
  Widget build(BuildContext context) {
    return Card(
      elevation: 8,
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            Row(
              children: [
                Icon(
                  loading ? Icons.hourglass_top : 
                  recognizedPerson.isNotEmpty ? Icons.verified_user : Icons.face,
                  color: loading ? Colors.orange : 
                         recognizedPerson.isNotEmpty && recognizedPerson != 'Unknown Person' 
                         ? Colors.green : Colors.blue,
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    status,
                    style: Theme.of(context).textTheme.bodyLarge?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
            ),
            if (recognizedPerson.isNotEmpty) ...[
              const SizedBox(height: 8),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.symmetric(vertical: 8, horizontal: 12),
                decoration: BoxDecoration(
                  color: recognizedPerson != 'Unknown Person' 
                      ? Colors.green.shade50 
                      : Colors.orange.shade50,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(
                    color: recognizedPerson != 'Unknown Person' 
                        ? Colors.green.shade200 
                        : Colors.orange.shade200,
                  ),
                ),
                child: Text(
                  recognizedPerson,
                  textAlign: TextAlign.center,
                  style: TextStyle(
                    fontWeight: FontWeight.bold,
                    color: recognizedPerson != 'Unknown Person' 
                        ? Colors.green.shade800 
                        : Colors.orange.shade800,
                  ),
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}

class _StatCard extends StatelessWidget {
  const _StatCard({
    required this.title,
    required this.value,
    required this.icon,
    required this.color,
  });

  final String title;
  final String value;
  final IconData icon;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Icon(icon, color: color, size: 32),
            const SizedBox(height: 8),
            Text(
              value,
              style: Theme.of(context).textTheme.headlineSmall?.copyWith(
                fontWeight: FontWeight.bold,
                color: color,
              ),
            ),
            Text(
              title,
              style: Theme.of(context).textTheme.bodySmall,
              textAlign: TextAlign.center,
            ),
          ],
        ),
      ),
    );
  }
}

class _RecentAttendanceList extends StatelessWidget {
  const _RecentAttendanceList({
    required this.records,
    required this.formatter,
  });

  final List<AttendanceRecord> records;
  final String Function(DateTime) formatter;

  @override
  Widget build(BuildContext context) {
    return Card(
      margin: const EdgeInsets.symmetric(horizontal: 16),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.history, color: Colors.teal),
                const SizedBox(width: 8),
                Text(
                  'Recent Attendance',
                  style: Theme.of(context).textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.bold,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            if (records.isEmpty)
              const Center(
                child: Padding(
                  padding: EdgeInsets.all(20),
                  child: Text(
                    'No attendance records yet.\nRegister people and start marking attendance!',
                    textAlign: TextAlign.center,
                    style: TextStyle(color: Colors.grey),
                  ),
                ),
              )
            else
              Expanded(
                child: ListView.separated(
                  itemCount: min(records.length, 5), // Show max 5 recent records
                  separatorBuilder: (_, index) => const Divider(height: 1),
                  itemBuilder: (context, index) {
                    final record = records[index];
                    return ListTile(
                      contentPadding: EdgeInsets.zero,
                      leading: CircleAvatar(
                        backgroundColor: Colors.green.shade100,
                        child: const Icon(Icons.person, color: Colors.green),
                      ),
                      title: Text(
                        record.personName,
                        style: const TextStyle(fontWeight: FontWeight.w600),
                      ),
                      subtitle: Text(formatter(record.timestamp)),
                      trailing: Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          Icon(
                            Icons.check_circle,
                            color: Colors.green,
                            size: 20,
                          ),
                          Text(
                            '${(record.confidence * 100).toInt()}%',
                            style: const TextStyle(fontSize: 10),
                          ),
                        ],
                      ),
                    );
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _BoxesPainter extends CustomPainter {
  _BoxesPainter(this.rects);

  final List<Rect> rects;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()
      ..color = Colors.greenAccent
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3;
    
    final shadowPaint = Paint()
      ..color = Colors.black26
      ..style = PaintingStyle.stroke
      ..strokeWidth = 5;
    
    for (final r in rects) {
      // Draw shadow
      canvas.drawRect(r.translate(2, 2), shadowPaint);
      // Draw main rectangle
      canvas.drawRect(r, paint);
    }
  }

  @override
  bool shouldRepaint(covariant CustomPainter oldDelegate) => true;
}
