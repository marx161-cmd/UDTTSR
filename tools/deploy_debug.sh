#!/usr/bin/env bash
set -euo pipefail

ADB_SERIAL="${ADB_SERIAL:-100.69.13.12:5555}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="/data/local/tmp/udttsr/kokoro_models"
BIN_DIR="/data/local/tmp/udttsr/bin"

"$ROOT/tools/collect_assets.py"
"$ROOT/gradlew" -p "$ROOT" assembleDebug

adb connect "$ADB_SERIAL" >/dev/null || true
adb -s "$ADB_SERIAL" install -r "$ROOT/app/build/outputs/apk/debug/app-debug.apk"
adb -s "$ADB_SERIAL" shell "mkdir -p '$BIN_DIR'"
adb -s "$ADB_SERIAL" push "$ROOT/app/src/main/jniLibs/arm64-v8a/libkokoro_g5_worker.so" "$BIN_DIR/libkokoro_g5_worker.so"
adb -s "$ADB_SERIAL" shell "chmod 755 '$BIN_DIR/libkokoro_g5_worker.so'"
adb -s "$ADB_SERIAL" shell "mkdir -p '$MODEL_DIR'"
adb -s "$ADB_SERIAL" push "$ROOT/dist/kokoro_models/." "$MODEL_DIR/"
adb -s "$ADB_SERIAL" shell pm grant com.termux.udttsr android.permission.POST_NOTIFICATIONS || true

echo "Installed UDTTSR debug APK and staged Kokoro G5 models in $MODEL_DIR"
