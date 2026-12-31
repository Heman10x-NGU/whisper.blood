# Raspberry Pi 4 feasibility check

The target is offline transcription of a single WAV file on 64-bit Raspberry Pi OS.
There is no Pi backend yet. [Blood 0.0.22](https://github.com/anomalyco/blood/releases/tag/v0.0.22)
ships a Linux ARM64 compiler, but [the package](../src/package.blood) links
the Apple Metal bridge only on macOS.

## Proposed first test

1. On a Pi 4, run `blood check` and record any compiler or platform errors
   before starting work on the backend.
2. Test a Linux CPU implementation of the [bridge](../src/metal_bridge.h)
   by loading `base.en` and comparing the log-Mel output for `audio/jfk.wav`
   with a reference run. This tests audio preprocessing before porting the
   encoder and decoder.
3. Once inference works, transcribe the same clip with `--lanes 1`. Compare
   the token IDs against the reference for the same decoding settings.
   Record the first mismatch, wall time, peak memory, Pi RAM and OS version.

Keep the CLI offline and verify the Linux binary has no network dependencies.
