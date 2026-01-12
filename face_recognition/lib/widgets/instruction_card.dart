import 'package:flutter/material.dart';

class InstructionCard extends StatelessWidget {
  const InstructionCard({
    super.key,
    required this.instructions,
    this.icon = Icons.info_outline,
    this.color = Colors.blue,
  });

  final List<String> instructions;
  final IconData icon;
  final Color color;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(16),
      decoration: BoxDecoration(
        color: color.withValues(alpha: 0.1),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(color: color.withValues(alpha: 0.3)),
      ),
      child: Column(
        children: [
          Icon(icon, color: color, size: 32),
          const SizedBox(height: 8),
          const Text(
            'Instructions:',
            style: TextStyle(fontWeight: FontWeight.bold, fontSize: 16),
          ),
          const SizedBox(height: 8),
          ...instructions.asMap().entries.map((entry) {
            return Padding(
              padding: const EdgeInsets.symmetric(vertical: 2),
              child: Text(
                '${entry.key + 1}. ${entry.value}',
                textAlign: TextAlign.center,
                style: const TextStyle(height: 1.4),
              ),
            );
          }),
        ],
      ),
    );
  }
}
