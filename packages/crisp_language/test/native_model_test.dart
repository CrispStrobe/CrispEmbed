@TestOn('vm')
library;

import 'dart:io';

import 'package:crisp_language/crispnlp.dart';
import 'package:test/test.dart';

void main() {
  test('install leaves a corrupt model intact until explicit repair', () async {
    final root = Directory.systemTemp.createTempSync();
    addTearDown(() => root.deleteSync(recursive: true));
    final host = NativeCrispNlpHost(directory: root);
    addTearDown(host.close);
    const model = CrispNlpModel.arabic;
    final file = File('${root.path}/${model.filename}')
      ..writeAsStringSync('broken');
    await expectLater(host.install(model), throwsFormatException);
    expect(file.readAsStringSync(), 'broken');
  });
  test('repair refuses both live and dangling symbolic links', () async {
    final root = Directory.systemTemp.createTempSync();
    addTearDown(() => root.deleteSync(recursive: true));
    final host = NativeCrispNlpHost(directory: root);
    addTearDown(host.close);
    const model = CrispNlpModel.arabic;
    final target = File('${root.path}/external')..writeAsStringSync('keep');
    final link = Link('${root.path}/${model.filename}')
      ..createSync(target.path);
    await expectLater(host.repair(model), throwsFormatException);
    expect(target.readAsStringSync(), 'keep');
    target.deleteSync();
    await expectLater(host.repair(model), throwsFormatException);
    expect(link.targetSync(), target.path);
  }, skip: Platform.isWindows);
}
