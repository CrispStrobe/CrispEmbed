import 'package:crispembed/src/crispembed.dart';

void main(List<String> args) {
  final model = CrispArabic(libPath: args.first, model: args.last);
  try {
    final result = model.process('سافر أحمد إلى القاهرة.');
    if (result['tokens'][0]['pos'] != 'VERB') throw StateError('POS');
    print('Dart ABI passed');
  } finally {
    model.dispose();
  }
}
