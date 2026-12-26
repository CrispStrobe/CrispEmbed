import 'dart:io';
import 'package:crispembed/src/crispembed.dart';

void main(List<String> args) {
  const samples = {
    'ar': 'سافر أحمد.',
    'he': 'הכנסת דנה בהצעה.',
    'la': 'Mārcus librum legit.',
    'fa': 'کتاب را می‌خوانم.',
    'grc': 'Ὁ παῖς γράφει.',
  };
  var count = 0;
  for (final file in Directory(args.last).listSync()) {
    final name = file.uri.pathSegments.last;
    if (!name.contains('_v2_') || !name.endsWith('.gguf')) continue;
    final lang = name.split('_').first;
    final pipeline = CrispNLP(
        language: lang, libPath: args.first, model: file.absolute.path);
    try {
      final result = pipeline.process(samples[lang]!);
      final tokens = result['tokens'] as List;
      if (tokens.where((t) => t['dep'] == 'root').length != 1) {
        throw StateError(name);
      }
      count++;
    } finally {
      pipeline.dispose();
    }
  }
  if (count != 60) throw StateError('Only $count models');
  print('Dart passed $count');
}
