# Known Gaps

Qualification reduces regression risk for the declared speech backend, but it
does not establish equivalence for every input, model, or execution environment.

## Coverage

- The qualification envelope uses a finite English fixture, silence-prefix
  cases, and synthetic long-probe coverage. It is not a multilingual corpus or
  an exhaustive numerical equivalence proof.
- Timing comparisons allow bounded numerical drift. Changes within the allowed
  tolerances, or outside the observed cases, can go undetected.
- Exact direct dependency pins do not lock transitive packages, OS libraries,
  `ffmpeg`, hardware, or every numerical kernel. A pass in one environment is
  not proof for all supported Python versions and hosts.

## Model assets and overrides

- The default Parakeet runtime checks readability and nonempty files without
  rehashing large assets on every invocation. Subsequent cache tampering that
  leaves those checks satisfied is not automatically detected or repaired.
- Arbitrary explicit model bundles and user dependency overrides are outside
  the qualification guarantee.
- Silero cache repair requires network availability and upstream bytes matching
  the expected digest.

## Speaker diarization

- Automatic speaker counting was validated on four public samples only.
  At the pinned settings, `eres2net-base` over-counted one of them.
- `--num-speakers N` is a requested cluster count, not a guarantee. On
  recordings of 10 seconds or less, sherpa skips clustering and N has no
  effect. Longer recordings can also return a different count: requesting 3
  on the pinned roughly 55-second two-speaker sample returned 2. sttx never
  changes turns to force a count. When speech was transcribed and the count
  differs, it emits one warning, `requested N speakers but diarization found M`,
  and still succeeds. Zero turns combine that message with the attribution
  warning; silence keeps only the existing no-speech warning.
- Files in an explicit `--diarization-model-dir` are checked for readability
  and nonempty contents but aren't hashed. Wrong or tampered files can pass
  these checks; arbitrary explicit assets are outside qualification coverage.
- Overlapping speech is attributed to one speaker per recognized word.
  Diarization doesn't separate voices. Words outside all turns take the
  nearest turn. With zero turns and recognized speech, every word receives
  `SPEAKER_00` with a warning.
- Qualification covers asset identity and one two-speaker fixture per
  configuration through the binding and pipeline gates. The signed timing
  record binds diarization through its backend fingerprint only; it doesn't
  add signed diarization timings or speaker-accuracy results.
- The first part of the `diarize` stage reports no progress because sherpa
  issues no callback while it segments the recording.
- Cost wasn't validated beyond 10 minutes of audio. The README's measured
  wall and CPU deltas come from 54.8 seconds on one machine. Peak RSS records
  the largest process, not the sum of memory across processes.
- Native diagnostics from the diarization worker are suppressed. A model file
  of the wrong kind that terminates native code surfaces only as a worker exit
  in `error: diarization failed: ...`, without the native explanation.
- Terminal Ctrl+C sends SIGINT to the whole process group. Just after the
  `diarize` stage starts, while its worker is starting, it can print a truncated
  Python traceback from multiprocessing's spawn bootstrap before
  `error: cancelled by SIGINT`. Exit code 130 is preserved, stdout stays empty,
  the temporary WAV is removed, and no process is left. Sending SIGINT or
  SIGTERM to the `sttx` process alone, or pressing Ctrl+C during inference,
  prints nothing extra. The diarization worker resets SIGINT and silences
  stderr only after its target starts; the model download workers install
  their signal handlers inside their worker functions too.

## Evidence boundaries

- Unit tests using fakes cannot establish the numerical behavior of native
  inference packages.
- Local qualification does not by itself prove hosted execution or publication.
- Filesystem setup and I/O failures can prevent evidence creation. Successful
  human-readable output alone is not proof that a qualification gate passed.
