import 'dart:convert';

class Person {
  final int? id;
  final String name;
  final String email;
  final List<double> faceEmbedding;
  final List<List<double>>? faceEmbeddings;
  final String imagePath;
  final DateTime createdAt;

  Person({
    this.id,
    required this.name,
    required this.email,
    required this.faceEmbedding,
    this.faceEmbeddings,
    required this.imagePath,
    required this.createdAt,
  });

  /// Returns the embeddings that should be used for matching.
  /// Falls back to the single stored [faceEmbedding] for older records.
  List<List<double>> get embeddingsForMatching {
    final samples = faceEmbeddings;
    if (samples == null || samples.isEmpty) {
      return [faceEmbedding];
    }
    return samples;
  }

  Map<String, dynamic> toMap() {
    return {
      'id': id,
      'name': name,
      'email': email,
      'face_embedding': faceEmbedding.join(','),
      'face_embeddings': faceEmbeddings == null
          ? null
          : jsonEncode(
              faceEmbeddings!.map((e) => e.toList(growable: false)).toList(),
            ),
      'image_path': imagePath,
      'created_at': createdAt.millisecondsSinceEpoch,
    };
  }

  factory Person.fromMap(Map<String, dynamic> map) {
    List<List<double>>? parsedSamples;
    final rawSamples = map['face_embeddings'];
    if (rawSamples is String && rawSamples.trim().isNotEmpty) {
      try {
        final decoded = jsonDecode(rawSamples);
        if (decoded is List) {
          parsedSamples = decoded
              .whereType<List>()
              .map(
                (row) => row
                    .map(
                      (v) => v is num
                          ? v.toDouble()
                          : double.tryParse(v.toString()) ?? 0.0,
                    )
                    .toList(growable: false),
              )
              .toList(growable: false);
        }
      } catch (_) {
        parsedSamples = null;
      }
    }

    return Person(
      id: map['id'],
      name: map['name'],
      email: map['email'],
      faceEmbedding: (map['face_embedding'] as String)
          .split(',')
          .map((e) => double.parse(e))
          .toList(),
      faceEmbeddings: parsedSamples,
      imagePath: map['image_path'],
      createdAt: DateTime.fromMillisecondsSinceEpoch(map['created_at']),
    );
  }
}
