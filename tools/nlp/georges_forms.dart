/// Export only those WORDS inflections attested in the supplied citations.
import 'dart:convert';
import 'dart:io';

import 'package:crisp_language/classical.dart';

Future<void> main(List<String> args) async {
  final words = <String>{};
  final pattern = RegExp(r'\p{L}+', unicode: true);
  await for (final line in File(
    args.single,
  ).openRead().transform(utf8.decoder).transform(const LineSplitter())) {
    final entry = jsonDecode(line) as Map<String, dynamic>;
    for (final sense in entry['senses'] as List) {
      for (final text in sense['citations'] as List) {
        words.addAll(
          pattern.allMatches(text as String).map((m) => m[0]!.toLowerCase()),
        );
      }
    }
  }
  for (final word in words) {
    for (final key in lookupLatin(
      word,
    ).map((r) => (r.lemma, r.pos.toUpperCase())).toSet()) {
      stdout.writeln(jsonEncode([key.$1, key.$2, word]));
    }
  }
}
