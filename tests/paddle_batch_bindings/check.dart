import 'dart:ffi';
import 'dart:typed_data';

import 'lib/paddle_batch.dart';

void check(bool value) {
  if (!value) throw StateError('Paddle batch binding test failed');
}

void main(List<String> args) {
  final batch = CrispPaddleBatch(DynamicLibrary.open(args[0]), args[1],
      threads: 1, slots: 2);
  check(batch.backend != null);
  final pixels = Uint8List(56 * 56 * 3);
  try {
    batch.submit(Uint8List(10), 56, 56);
    throw StateError('accepted short buffer');
  } on ArgumentError {
    // Invalid input was rejected before crossing the FFI boundary.
  }
  final a = batch.submit(pixels, 56, 56, maxTokens: 2);
  pixels.fillRange(0, pixels.length, 255);
  final b = batch.submit(pixels, 56, 56, maxTokens: 8);
  final stop = batch.submit(pixels, 56, 56, maxTokens: 4);
  final short = batch.submit(pixels, 56, 56, maxTokens: 1);
  check(a.output == null && stop.cancel());
  check(batch.step() && !batch.step());
  check(batch.stats.peakWidth == 2 && batch.stats.sharedSteps == 1);
  check(batch.stats.peakPrefillWidth == 2);
  final pending = batch.submit(pixels, 56, 56, maxTokens: 4);
  batch.dispose();
  batch.dispose();
  check(pending.status == PaddleStatus.cancelled &&
      stop.status == PaddleStatus.cancelled);
  check(stop.output == null && !a.cancel());
  final output = a.output!;
  a.dispose();
  a.dispose();
  check(output.text == 'A' && output.status == PaddleStatus.eos);
  check(output.tokens.join(',') == '3,2' && output.terminalToken == 2);
  check(output.confidences.last != b.output!.confidences.last);
  final capped = short.output!;
  check(capped.status == PaddleStatus.limit &&
      capped.terminalToken == null &&
      capped.tokens.single == 3);
  for (final request in [b, stop, short, pending]) {
    request.dispose();
  }
  print('Dart Paddle batch lifecycle passed');
}
