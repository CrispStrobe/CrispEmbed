import 'dart:convert';
import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

enum PaddleStatus { pending, eos, limit, repeat, cancelled, error }

/// Scheduling class for a submission. Bulk is the default FIFO class;
/// interactive work receives the configured weighted share under contention.
enum PaddlePriority { bulk, interactive }

enum PaddleMemoryState {
  disabled,
  withinBudget,
  constrained,
  recovering,
  recovered,
}

/// Copied data. It remains valid after both handles have been disposed.
final class PaddleOutput {
  final PaddleStatus status;
  final String text;
  final Int32List tokens;
  final Float32List confidences;
  final int? terminalToken;
  PaddleOutput._(this.status, this.text, this.tokens, this.confidences,
      this.terminalToken);
}

/// Snapshot of the native scheduler counters, returned by value.
final class PaddleStats extends Struct {
  @Uint64()
  external int decodeSteps;
  @Uint64()
  external int sharedSteps;
  @Uint64()
  external int decodedTokens;
  @Uint64()
  external int gpuProjectionSteps;
  @Int32()
  external int peakWidth;
  @Int32()
  external int peakPrefillWidth;
}

/// Snapshot of the two priority classes, returned by value.
final class PaddleSchedule extends Struct {
  @Uint64()
  external int bulkQueued;
  @Uint64()
  external int interactiveQueued;
  @Uint32()
  external int interactiveWeight;
  @Uint32()
  external int reserved;
  @Uint64()
  external int bulkAdmitted;
  @Uint64()
  external int interactiveAdmitted;
  @Uint64()
  external int contentionAdmissions;
}

final class PaddleMemory extends Struct {
  @Uint64()
  external int reserveBytes;
  @Uint64()
  external int recoverBytes;
  @Uint32()
  external int recoverSamples;
  @Uint32()
  external int constrained;
  @Uint64()
  external int backoffs;
  @Uint64()
  external int rejections;
}

typedef _Handle = Pointer<Void>;
typedef _Action = int Function(_Handle);
typedef _ActionNative = Int32 Function(_Handle);
typedef _Free = void Function(_Handle);
typedef _FreeNative = Void Function(_Handle);
typedef _Submit = _Handle Function(
    _Handle, Pointer<Uint8>, int, int, int, Pointer<Utf8>, int);
typedef _SubmitNative = _Handle Function(
    _Handle, Pointer<Uint8>, Int32, Int32, Int32, Pointer<Utf8>, Int32);
typedef _SubmitPriority = _Handle Function(
    _Handle, Pointer<Uint8>, int, int, int, Pointer<Utf8>, int, int);
typedef _SubmitPriorityNative = _Handle Function(
    _Handle, Pointer<Uint8>, Int32, Int32, Int32, Pointer<Utf8>, Int32, Int32);
typedef _ObserveMemory = int Function(_Handle, int);
typedef _ObserveMemoryNative = Int32 Function(_Handle, Uint64);
typedef _DeviceMemoryNative = Int32 Function(_Handle, Pointer<Uint64>, Pointer<Uint64>);
typedef _DeviceMemory = int Function(_Handle, Pointer<Uint64>, Pointer<Uint64>);

class _Api {
  final DynamicLibrary lib;
  _Api(this.lib);

  late final init = lib.lookupFunction<
      _Handle Function(Pointer<Utf8>, Int32, Int32),
      _Handle Function(
          Pointer<Utf8>, int, int)>('crispembed_paddle_batch_init');
  late final submit =
      lib.lookupFunction<_SubmitNative, _Submit>('crispembed_paddle_submit');
  late final submitPriority = lib.lookupFunction<_SubmitPriorityNative,
      _SubmitPriority>('crispembed_paddle_submit_priority');
  late final step =
      lib.lookupFunction<_ActionNative, _Action>('crispembed_paddle_step');
  late final stats = lib.lookupFunction<PaddleStats Function(_Handle),
      PaddleStats Function(_Handle)>('crispembed_paddle_batch_stats');
  late final schedule = lib.lookupFunction<PaddleSchedule Function(_Handle),
      PaddleSchedule Function(_Handle)>('crispembed_paddle_batch_schedule_v1');
  late final observeMemory = lib.lookupFunction<_ObserveMemoryNative,
      _ObserveMemory>('crispembed_paddle_batch_observe_memory');
  late final memory = lib.lookupFunction<PaddleMemory Function(_Handle),
      PaddleMemory Function(_Handle)>('crispembed_paddle_batch_memory_v1');
  late final sampleDeviceMemory = lib.lookupFunction<Int32 Function(_Handle),
      int Function(_Handle)>('crispembed_paddle_batch_sample_device_memory');
  late final deviceMemory = lib.lookupFunction<_DeviceMemoryNative, _DeviceMemory>(
      'crispembed_paddle_batch_device_memory');
  late final backend = lib.lookupFunction<Pointer<Utf8> Function(_Handle),
      Pointer<Utf8> Function(_Handle)>('crispembed_paddle_batch_backend');
  late final free =
      lib.lookupFunction<_FreeNative, _Free>('crispembed_paddle_batch_free');
  late final cancel =
      lib.lookupFunction<_ActionNative, _Action>('crispembed_paddle_cancel');
  late final poll =
      lib.lookupFunction<_ActionNative, _Action>('crispembed_paddle_poll');
  late final terminal = lib.lookupFunction<_ActionNative, _Action>(
      'crispembed_paddle_terminal_token');
  late final text = lib.lookupFunction<Pointer<Uint8> Function(_Handle),
      Pointer<Uint8> Function(_Handle)>('crispembed_paddle_text');
  late final textSize =
      lib.lookupFunction<Size Function(_Handle), int Function(_Handle)>(
          'crispembed_paddle_text_size');
  late final tokens = lib.lookupFunction<
      Pointer<Int32> Function(_Handle, Pointer<Int32>),
      Pointer<Int32> Function(
          _Handle, Pointer<Int32>)>('crispembed_paddle_tokens');
  late final confidences = lib.lookupFunction<
      Pointer<Float> Function(_Handle, Pointer<Int32>),
      Pointer<Float> Function(
          _Handle, Pointer<Int32>)>('crispembed_paddle_confidences');
  late final release =
      lib.lookupFunction<_FreeNative, _Free>('crispembed_paddle_request_free');
}

bool _positiveInt32(int n) => n > 0 && n <= 0x7fffffff;

/// Experimental continuous PaddleOCR-VL decoding. Enable CRISPEMBED_PADDLE_BATCH=1.
/// Use a worker isolate to drive [step] synchronously. Dispose the batch and
/// each request separately. Disposing the batch cancels remaining requests.
final class CrispPaddleBatch {
  final _Api _api;
  _Handle _handle = nullptr;

  CrispPaddleBatch(DynamicLibrary lib, String path,
      {int threads = 4, int slots = 2})
      : _api = _Api(lib) {
    if (path.isEmpty ||
        path.contains('\u0000') ||
        !_positiveInt32(threads) ||
        threads > 256 ||
        slots < 1 ||
        slots > 16) {
      throw ArgumentError('Invalid model path, thread count or slots');
    }
    _handle = using((arena) =>
        _api.init(path.toNativeUtf8(allocator: arena), threads, slots));
    if (_handle == nullptr)
      throw StateError('Paddle batch or model initialization failed');
  }

  _Handle get _live {
    if (_handle == nullptr) throw StateError('Paddle batch disposed');
    return _handle;
  }

  /// Copies packed, interleaved gray/RGB/RGBA pixels and the prompt.
  PaddleRequest submit(Uint8List pixels, int width, int height,
      {int channels = 3,
      String prompt = 'OCR:',
      int maxTokens = 512,
      PaddlePriority priority = PaddlePriority.bulk}) {
    final batch = _live;
    if (!_positiveInt32(width) ||
        !_positiveInt32(height) ||
        !const [1, 3, 4].contains(channels) ||
        width > 32768 ||
        height > 32768 ||
        width * height > 64000000 ||
        pixels.length != width * height * channels ||
        prompt.isEmpty ||
        prompt.contains('\u0000') ||
        utf8.encode(prompt).length > 4096 ||
        !_positiveInt32(maxTokens) ||
        maxTokens > 8192) {
      throw ArgumentError('Invalid image, prompt or token budget');
    }
    return using((arena) {
      final buffer = arena<Uint8>(pixels.length);
      buffer.asTypedList(pixels.length).setAll(0, pixels);
      final handle = _api.submitPriority(batch, buffer, width, height, channels,
          prompt.toNativeUtf8(allocator: arena), maxTokens, priority.index);
      if (handle == nullptr)
        throw StateError('Invalid submission or Paddle queue full');
      return PaddleRequest._(_api, handle);
    });
  }

  /// Advances one turn. Returns false when idle.
  bool step() {
    final result = _api.step(_live);
    if (result < 0) throw StateError('Paddle driver error');
    return result != 0;
  }

  PaddleStats get stats => _api.stats(_live);
  PaddleSchedule get schedule => _api.schedule(_live);
  PaddleMemory get memory => _api.memory(_live);

  /// Reports measured free device bytes to the admission memory policy.
  PaddleMemoryState observeMemory(int availableBytes) {
    if (availableBytes < 0) throw ArgumentError('availableBytes must be non-negative');
    return PaddleMemoryState.values[_api.observeMemory(_live, availableBytes)];
  }

  /// Queries the selected backend device memory and feeds free bytes to the
  /// admission memory policy.
  PaddleMemoryState sampleDeviceMemory() =>
      PaddleMemoryState.values[_api.sampleDeviceMemory(_live)];

  /// Backend-reported [free, total] device bytes, or null when unavailable.
  List<int>? deviceMemory() => using((arena) {
        final free = arena<Uint64>(), total = arena<Uint64>();
        return _api.deviceMemory(_live, free, total) == 1
            ? [free.value, total.value]
            : null;
      });

  String? get backend {
    final name = _api.backend(_live);
    return name == nullptr ? null : name.toDartString();
  }

  void dispose() {
    if (_handle != nullptr) {
      _api.free(_handle);
      _handle = nullptr;
    }
  }
}

final class PaddleRequest {
  final _Api _api;
  _Handle _handle;
  PaddleRequest._(this._api, this._handle);

  _Handle get _live {
    if (_handle == nullptr) throw StateError('Paddle request disposed');
    return _handle;
  }

  bool cancel() => _api.cancel(_live) == 1;
  PaddleStatus get status => PaddleStatus.values[_api.poll(_live)];

  /// Pending, cancelled and failed requests have no output.
  PaddleOutput? get output {
    final s = status;
    if (s != PaddleStatus.eos &&
        s != PaddleStatus.limit &&
        s != PaddleStatus.repeat) return null;
    return using((arena) {
      final n = arena<Int32>();
      final m = arena<Int32>();
      final text = _api.text(_live);
      final tokens = _api.tokens(_live, n);
      final scores = _api.confidences(_live, m);
      if (text == nullptr ||
          tokens == nullptr ||
          scores == nullptr ||
          n.value <= 0 ||
          n.value != m.value) {
        throw StateError('Malformed Paddle result');
      }
      final terminal = _api.terminal(_live);
      return PaddleOutput._(
          s,
          utf8.decode(text.asTypedList(_api.textSize(_live)),
              allowMalformed: true),
          Int32List.fromList(tokens.asTypedList(n.value)),
          Float32List.fromList(scores.asTypedList(n.value)),
          terminal >= 0 ? terminal : null);
    });
  }

  void dispose() {
    if (_handle != nullptr) {
      _api.release(_handle);
      _handle = nullptr;
    }
  }
}
