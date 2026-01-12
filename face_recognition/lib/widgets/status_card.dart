import 'package:flutter/material.dart';

class StatusCard extends StatelessWidget {
  const StatusCard({
    super.key,
    required this.status,
    this.recognizedPerson,
    this.confidence,
    this.loading = false,
  });

  final String status;
  final String? recognizedPerson;
  final double? confidence;
  final bool loading;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isRecognized =
        recognizedPerson != null &&
        recognizedPerson!.isNotEmpty &&
        recognizedPerson != 'Unknown Person';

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
                  loading
                      ? Icons.hourglass_top
                      : isRecognized
                      ? Icons.verified_user
                      : Icons.face,
                  color: loading
                      ? Colors.orange
                      : isRecognized
                      ? Colors.green
                      : Colors.blue,
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    status,
                    style: theme.textTheme.bodyLarge?.copyWith(
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
              ],
            ),
            if (recognizedPerson != null && recognizedPerson!.isNotEmpty) ...[
              const SizedBox(height: 12),
              Container(
                width: double.infinity,
                padding: const EdgeInsets.all(12),
                decoration: BoxDecoration(
                  color: isRecognized
                      ? Colors.green.shade50
                      : Colors.orange.shade50,
                  borderRadius: BorderRadius.circular(8),
                  border: Border.all(
                    color: isRecognized
                        ? Colors.green.shade200
                        : Colors.orange.shade200,
                  ),
                ),
                child: Column(
                  children: [
                    Text(
                      recognizedPerson!,
                      textAlign: TextAlign.center,
                      style: TextStyle(
                        fontWeight: FontWeight.bold,
                        fontSize: 16,
                        color: isRecognized
                            ? Colors.green.shade800
                            : Colors.orange.shade800,
                      ),
                    ),
                    if (isRecognized &&
                        confidence != null &&
                        confidence! > 0) ...[
                      const SizedBox(height: 4),
                      Text(
                        'Confidence: ${(confidence! * 100).toStringAsFixed(1)}%',
                        style: TextStyle(
                          fontSize: 12,
                          color: Colors.green.shade600,
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ],
          ],
        ),
      ),
    );
  }
}
