import 'dart:convert';
import 'package:crisp_language/classical.dart';

/// Supply a complete CrispNLP document with -Dprediction=<JSON>.
void main() {
  const doc = String.fromEnvironment('prediction');
  final text = doc.isEmpty
      ? 'In principio creavit Deus caelum et terram.'
      : jsonDecode(doc)['text'] as String;
  final result = doc.isEmpty
      ? analyzeLatin(text)
      : analyzePrediction('la', text, doc, model: 'local');
  print(jsonEncode(result.toJson()));
}
