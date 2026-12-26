# BLOCKED: one case of the frozen `tests/check_inputs.py` cannot pass

Ticket: M1 (malformed-input checks). Status: 18 of 19 cases pass. The failing case is a defect
in the frozen test, not in the loader. The test was not edited (rule 3).

## Failing command

```text
$ bash tests/py.sh tests/check_inputs.py
FAIL wrong magic: exit 0: n_vocab 51864
n_audio_ctx 1500
... (the normal info output of a valid model)
tensors 245
18 of 19 input cases passed
```

## Why it cannot pass

`tests/check_inputs.py` line 62 builds the "wrong magic" file as `b"lmgg" + model[4:]`. The magic
number 0x67676d6c is stored little-endian, so a real model file starts with the bytes `lmgg`:

```text
$ head -c 4 models/ggml-base.en.bin | xxd
00000000: 6c6d 6767                                lmgg
```

The test file is therefore byte-identical to `models/ggml-base.en.bin`. A correct loader must
accept it; rejecting it would mean rejecting every valid model.

## Evidence that the loader rejects a wrong magic number

```text
$ ./whisper_blood info magic_ggml.bin     # first 4 bytes "ggml", rest of base.en
error: .../magic_ggml.bin is not a ggml Whisper model: wrong magic number 1819109223
exit 1
$ ./whisper_blood info magic_gmgg.bin     # first 4 bytes "gmgg"
error: .../magic_gmgg.bin is not a ggml Whisper model: wrong magic number 1734831463
exit 1
```

## What the owner needs to decide

Change line 62 to a real wrong magic, for example `b"ggml" + model[4:]`, then refreeze its hash
in `docs/FROZEN.sha256`. Until then, `verify.sh m1` and every later stage end with
`FAILED: bash tests/py.sh tests/check_inputs.py` (after the Gate 0 line described in
`docs/GATE0.md`).
