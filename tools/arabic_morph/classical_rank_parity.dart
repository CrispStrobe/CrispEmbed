import 'dart:convert';
import 'dart:io';

import 'classical_rank.dart';

// Cross-check the portable reader with the CLI on the same morphology output.
void main(List<String> args) {
  if (args.length != 2) {
    stderr.writeln(
      'Usage: dart classical_rank_parity.dart input.tsv ranked.jsonl',
    );
    exitCode = 2;
    return;
  }
  final sentences = File(args[0])
      .readAsLinesSync()
      .where((line) => line.isNotEmpty)
      .map((line) => line.split('\t'))
      .toList();
  final output = File(args[1]).readAsLinesSync();
  if (sentences.length != output.length) {
    throw StateError(
      'Expected ${sentences.length} sentences, got ${output.length}',
    );
  }
  var checked = 0;
  for (var s = 0; s < sentences.length; s++) {
    final words = sentences[s];
    final tokens = (jsonDecode(output[s]) as Map)['tokens'] as List;
    if (tokens.length != words.length) {
      throw StateError('Mismatched token counts in sentence $s');
    }
    List<Map<String, String>> previousAnalyses = const [];
    List<int>? previousRanks;
    for (var t = 0; t < tokens.length; t++) {
      final token = tokens[t] as Map;
      final analyses = [
        for (final fields in token['analyses'] as List)
          <String, String>{
            for (final pair in fields as List)
              if ((pair as List)[1] is String)
                pair[0] as String: pair[1] as String,
          },
      ];
      final nativeRanks = (token['rank'] as List).cast<int>();
      final classicalRanks = (token['classicalRank'] as List).cast<int>();
      final ordered = rankClassicalArabic(
        words[t],
        analyses,
        nativeRanks: nativeRanks,
        previousWord: t == 0 ? null : words[t - 1],
        previousAnalyses: previousAnalyses,
        previousNativeRanks: previousRanks,
      );
      if (classicalRanks.length != ordered.length) {
        throw StateError('Missing candidate ranks at sentence $s token $t');
      }
      for (var rank = 0; rank < ordered.length; rank++) {
        if (classicalRanks[ordered[rank]] != rank) {
          throw StateError('Rank mismatch at sentence $s token $t');
        }
      }
      checked += ordered.length;
      previousAnalyses = analyses;
      previousRanks = nativeRanks;
    }
  }
  stdout.writeln(
    'Matched $checked candidate ranks across ${sentences.length} sentences.',
  );
}
