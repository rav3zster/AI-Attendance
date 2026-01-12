class AttendanceRecord {
  final int? id;
  final int personId;
  final String personName;
  final DateTime timestamp;
  final String status; // 'present', 'absent'
  final double confidence;

  AttendanceRecord({
    this.id,
    required this.personId,
    required this.personName,
    required this.timestamp,
    required this.status,
    required this.confidence,
  });

  Map<String, dynamic> toMap() {
    return {
      'id': id,
      'person_id': personId,
      'person_name': personName,
      'timestamp': timestamp.millisecondsSinceEpoch,
      'status': status,
      'confidence': confidence,
    };
  }

  factory AttendanceRecord.fromMap(Map<String, dynamic> map) {
    return AttendanceRecord(
      id: map['id'],
      personId: map['person_id'],
      personName: map['person_name'],
      timestamp: DateTime.fromMillisecondsSinceEpoch(map['timestamp']),
      status: map['status'],
      confidence: map['confidence'],
    );
  }
}
