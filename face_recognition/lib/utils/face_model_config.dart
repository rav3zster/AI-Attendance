/// Face model configuration.
///
/// Option B: switch to a stronger model by placing a `.tflite` under
/// `assets/models/` and updating this constant.
///
/// Notes:
/// - Changing models requires re-registering persons, because embeddings from
///   different models are not comparable.
/// - The model must be an embedding model that outputs a 1-D float vector.
const String kFaceModelAssetPath = 'assets/models/mobilefacenet.tflite';

/// Normalization for input pixels.
///
/// `minus1to1` matches the current MobileFaceNet preprocessing:
///   (channel/255 - 0.5) / 0.5  -> [-1, 1]
///
/// Some models expect `zero1`:
///   channel/255 -> [0, 1]
///
/// Keep this as `minus1to1` unless your new model explicitly says otherwise.
enum FaceInputNormalization { minus1to1, zero1 }

const FaceInputNormalization kFaceInputNormalization =
    FaceInputNormalization.minus1to1;
