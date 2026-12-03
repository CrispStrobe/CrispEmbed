#!/usr/bin/env bash
set -euo pipefail
run_dir="$ANDROID_RUN"
remote="/data/local/tmp/crispembed-arabic-morph-$GITHUB_RUN_ID"
adb shell "mkdir -p $remote"
adb push "$run_dir/test-arabic-morph" "$run_dir/installed-consumer" "$run_dir/libcrispembed-ar-morph.so" "$remote/"
adb shell "chmod 755 $remote/test-arabic-morph $remote/installed-consumer"
adb exec-out "cd $remote && TMPDIR=$remote LD_LIBRARY_PATH=$remote ./test-arabic-morph" > "$run_dir/contract.stdout"
adb exec-out "cd $remote && LD_LIBRARY_PATH=$remote ./installed-consumer" > "$run_dir/consumer.stdout"
adb shell getprop ro.build.version.sdk | tr -d '\r' > "$run_dir/api.txt"
