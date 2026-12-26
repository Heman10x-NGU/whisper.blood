#!/usr/bin/env bash
# Fetches and checks every model, audio file, and baseline build. Run from the repo root.
# Safe to rerun: a file that is already present with the right SHA256 is kept.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models audio vendor

sha() { shasum -a 256 "$1" | cut -d' ' -f1; }
fetch() { # URL PATH SHA256
  local url=$1 path=$2 want=$3
  if [ -f "$path" ] && [ "$(sha "$path")" = "$want" ]; then echo "ok $path"; return; fi
  echo "downloading $url"
  curl -fL --retry 3 -o "$path.part" "$url"
  local got; got=$(sha "$path.part")
  if [ "$got" != "$want" ]; then echo "FAILED: $path has SHA256 $got, expected $want"; exit 1; fi
  mv "$path.part" "$path"; echo "ok $path"
}

HF=https://huggingface.co/ggerganov/whisper.cpp/resolve/main
OA=https://openaipublic.azureedge.net/main/whisper/models
fetch "$HF/ggml-base.en.bin" models/ggml-base.en.bin a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002
fetch "$HF/ggml-small.en.bin" models/ggml-small.en.bin c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d
fetch "$OA/25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead/base.en.pt" models/base.en.pt 25a8566e1d0c1e2231d1c762132cd20e0f96a85d16145c3a00adf5d1ac670ead
fetch "$OA/f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872/small.en.pt" models/small.en.pt f953ad0fd29cacd07d5a9eda5624af0f6bcf2258be67c92b79389873d91e0872
fetch https://github.com/ggml-org/whisper.cpp/raw/master/samples/jfk.wav audio/jfk.wav 59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e

# LibriSpeech test-clean (CC BY 4.0).
LS=vendor/librispeech
if [ ! -d "$LS/LibriSpeech/test-clean/1284" ]; then
  mkdir -p "$LS"
  curl -fL --retry 3 -o "$LS/test-clean.tar.gz" https://www.openslr.org/resources/12/test-clean.tar.gz
  tar -xzf "$LS/test-clean.tar.gz" -C "$LS"
fi
bash tests/py.sh tests/build_audio.py "$LS/LibriSpeech/test-clean" audio

# whisper.cpp v1.9.6, the baseline.
WC=vendor/whisper.cpp
if [ ! -x "$WC/build/bin/whisper-cli" ]; then
  [ -d "$WC" ] || git clone --branch v1.9.6 --depth 1 https://github.com/ggml-org/whisper.cpp "$WC"
  (cd "$WC" && cmake -B build -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF && cmake --build build -j 8)
fi
got=$(git -C "$WC" rev-parse HEAD)
if [ "$got" != 96ec4d9823e9d0211944172da35f9f29134af990 ]; then echo "FAILED: whisper.cpp is at $got, expected v1.9.6"; exit 1; fi
echo "ok $WC at v1.9.6"
