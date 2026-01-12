import 'package:flutter/material.dart';
import '../models/attendance_record.dart';

class AttendanceListItem extends StatelessWidget {
  const AttendanceListItem({
    super.key,
    required this.record,
    required this.formatter,
  });

  final AttendanceRecord record;
  final String Function(DateTime) formatter;

  @override
  Widget build(BuildContext context) {
    final isPresent = record.status == 'present';
    final statusColor = isPresent ? Colors.green : Colors.red;
    final confidenceColor = record.confidence > 0.8
        ? Colors.green
        : Colors.orange;

    return Card(
      elevation: 1,
      margin: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
      child: ListTile(
        contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
        leading: CircleAvatar(
          backgroundColor: statusColor.shade100,
          child: Icon(
            isPresent ? Icons.check : Icons.close,
            color: statusColor,
          ),
        ),
        title: Text(
          record.personName,
          style: const TextStyle(fontWeight: FontWeight.bold),
        ),
        subtitle: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const SizedBox(height: 4),
            Text(formatter(record.timestamp)),
            const SizedBox(height: 2),
            Text(
              'Confidence: ${(record.confidence * 100).toStringAsFixed(1)}%',
              style: TextStyle(
                color: confidenceColor,
                fontSize: 12,
                fontWeight: FontWeight.w500,
              ),
            ),
          ],
        ),
        trailing: Container(
          padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
          decoration: BoxDecoration(
            color: statusColor.shade50,
            borderRadius: BorderRadius.circular(12),
            border: Border.all(color: statusColor.shade200),
          ),
          child: Text(
            record.status.toUpperCase(),
            style: TextStyle(
              color: statusColor.shade800,
              fontSize: 11,
              fontWeight: FontWeight.bold,
            ),
          ),
        ),
        isThreeLine: true,
      ),
    );
  }
}
