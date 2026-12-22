# sttx

`sttx` is a standalone Linux CPU transcription command. It normalizes one
audio/video file with `ffmpeg`, runs NVIDIA Parakeet TDT 0.6B v3 through the
`sherpa-onnx` Python bindings, and writes timestamped JSON and plain text
transcripts. Add `--diarize` to label speakers within a recording.

## Installation

`sttx` officially supports Linux and requires Python 3.11, 3.12, or 3.13. Its
native dependencies also publish macOS and Windows packages, but `sttx` uses
Unix process-group APIs and its process lifecycle is currently tested only on
Linux.

### Install ffmpeg

Install `ffmpeg` separately and make sure it is available on `PATH`. The
application invokes it for every input, including WAV files that already have
the target format.

### Install sttx from PyPI

Install the published [`sttx` package from PyPI](https://pypi.org/project/sttx/):

```bash
python -m pip install sttx
sttx --version
```

This installs the `sttx` console command and its Python runtime dependencies.

## Quickstart

```bash
sttx recording.mp4
```

The default output directory is `./transcriptions`. For `recording.mp4`, a
successful run prints these two paths to stdout and writes both files:

```text
transcriptions/recording.json
transcriptions/recording.txt
```

Existing output files are replaced atomically.

## Command-line interface

The complete public surface is:

```text
usage: sttx [-h] [-o STEM] [-d DIR] [--model-dir DIR] [--diarize]
            [--speaker-model {titanet-small,eres2net-base}] [--num-speakers N]
            [--diarization-model-dir DIR] [-ts] [-v] [--debug]
            [--log-format {text,json}] [--version]
            media
```

- `media` — required positional path to one local audio/video file.
- `-h`, `--help` — show usage and exit.
- `-o STEM`, `--output-name STEM` — output filename stem. The program adds
  `.json` and `.txt`; a path or an existing suffix is rejected.
- `-d DIR`, `--outdir DIR` — output directory. Relative paths are
  resolved from the current directory; the default is `./transcriptions`.
- `--model-dir DIR` — use a local, offline model bundle instead of
  acquiring model assets.
- `--diarize` — label speakers in JSON/TXT outputs using local CPU diarization.
- `--speaker-model {titanet-small,eres2net-base}` — choose the speaker embedding
  model for `--diarize`; the default is `titanet-small`.
- `--num-speakers N` — request a speaker count of at least 1 for `--diarize`;
  without it, the count is detected automatically. The result can differ from N.
- `--diarization-model-dir DIR` — use local diarization files with `--diarize`.
  The directory must contain the segmentation model and the selected speaker model.
- `-ts`, `--timestamp` — write each TXT line as
  `[HH:MM:SS.mmm --> HH:MM:SS.mmm] text`.
  This affects TXT contents only; JSON is unchanged.
- `-v`, `--verbose` — write elapsed-time pipeline stage messages and live
  transcription progress to stderr, plus the `diarize` stage and its
  `diarize_progress` records when enabled. Diarization progress is reported at
  most ten times; its initial segmentation phase has no progress callbacks.
  Text transcription logs include a 20-character ASCII
  bar, processed audio position, real-time factor, estimated time remaining,
  and a final duration/real-time-factor summary. In an interactive terminal,
  an elapsed-time prefix and progress bar redraw in place ten times per second;
  redirected stderr receives readable line-oriented progress snapshots.
- `--debug` — enable pipeline progress plus diagnostic details on stderr:
  ffmpeg arguments, the normalized WAV path, model source and asset paths/sizes,
  stage timings, live ASR scan/VAD/decode activity, reported language, word
  counts, and an aggregate ASR summary. Diarized runs also report the selected
  speaker model, requested count, local diarization directory, asset source,
  and segmentation/embedding paths and sizes. It includes a traceback for
  unexpected failures and never prints transcript content.
- `--log-format {text,json}` — format enabled stderr diagnostics as human text
  (the default) or JSON Lines. JSON records have stable `event` and
  `elapsed_seconds` fields plus event-specific data such as `stage`,
  `audio_seconds`, `percent`, and `eta_seconds`; use it with `-v` or `--debug`
  for machine-consumable pipeline telemetry.
- `--version` — print `sttx 0.1.3` and exit. <!-- x-release-please-version -->

There is no language option: the model reports a language when available and
the JSON writer falls back to `"auto"`.

## Streams and exit codes

On a successful transcription, stdout contains exactly two newline-separated
paths, JSON first and TXT second. The application writes diagnostics to
stderr: argument usage/errors, environment or runtime errors, the no-speech
and diarization warnings, optional verbose stage and live-progress messages, and debug
diagnostics. `--help` and `--version` are the usual argparse exceptions: their
informational text is printed to stdout and they exit successfully.

With `--log-format json`, enabled diagnostic records are one JSON object per
stderr line. Successful invocations still print only the two output paths to
stdout. Argument usage, `--help`, `--version`, and signal cancellation retain
their normal argparse or cancellation text behavior.

The process exits with:

- `0` — transcription completed, including a silence/no-speech input.
- `1` — input or environment failure (for example an unreadable file,
  unavailable `ffmpeg`, missing model asset, or output filesystem failure).
- `2` — argument/usage failure or transcription/decode failure.
- `130` — clean cancellation after SIGINT.
- `143` — clean cancellation after SIGTERM.

Diarization usage errors return 2 before normalization or model acquisition:
an unknown speaker model; `--speaker-model`, `--num-speakers`, or
`--diarization-model-dir` without `--diarize`; a non-integer count or a count
below 1; or `--model-dir` with `--diarize` but no
`--diarization-model-dir`. A missing, unreadable or empty file in
`--diarization-model-dir` returns 1. Explicit files aren't hashed. In the
cache, a missing or corrupt file is downloaded again; a failed download, or
downloaded bytes that don't match the pinned SHA-256, return 1. An unloadable
model, invalid speaker turns, or a crashed diarization worker returns 2 with
`error: diarization failed: ...`.

Errors are emitted on stderr with an `error:` prefix. A cancellation also
prints a short cancellation diagnostic on stderr. Temporary normalized audio is
removed during success, failure, and signal cleanup. SIGINT and SIGTERM also
stop diarization downloads and inference workers and remove download staging files.

## Model acquisition and cache

Without `--model-dir`, sttx resolves
`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8` at the pinned revision
`2bda32ec70b097a55adaa07d9a7173915b43cc78`. Both local-only lookup and network
acquisition request that exact revision, not the repository's current head.
Missing Parakeet assets are downloaded into the Hugging Face cache.

Acquisition is local-first: a complete local snapshot of the pinned revision
is reused without a refresh request. Network acquisition is attempted only
when that snapshot is missing or incomplete. Runtime checks require readable,
nonempty Parakeet assets; the large model files are not rehashed on every run.
Qualification separately checks their declared SHA-256 identities.

Silero VAD is stored at `~/.cache/sttx/silero_vad.onnx`. Its SHA-256 is checked
before reuse. A missing, unreadable, empty, or hash-mismatched cache entry
triggers reacquisition. Downloaded bytes are staged and verified against the
[backend contract](src/sttx/backend_contract.py) before atomic replacement.
A bad download fails rather than replacing an existing final file; its staging
file is cleaned up. A valid warm Silero cache needs no download.

For an offline run, `--model-dir` must point to a flat directory containing the
complete five-file bundle below. These exact filenames are required and each
file must be readable and non-empty; extra files are not consumed:

```text
encoder.int8.onnx
decoder.int8.onnx
joiner.int8.onnx
tokens.txt
silero_vad.onnx
```

Explicit bundles remain zero-network and use the same filename, readability,
and nonempty checks as before. They are not subjected to the default model's
revision or checksum policy and do not participate in automatic cache repair.
Arbitrary offline bundles and explicit dependency overrides are outside the
qualification guarantees.

### Diarization assets

`--diarize` uses three pinned files across the two speaker models:

- Shared float32 segmentation: `model.onnx`, from Hugging Face
  [`csukuangfj/sherpa-onnx-pyannote-segmentation-3-0`](https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/tree/9403a6902bb58e3d5ae8c7e77c3422de279db2e0),
  revision `9403a6902bb58e3d5ae8c7e77c3422de279db2e0`.
  SHA-256: `220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079`.
- `titanet-small`: `nemo_en_titanet_small.onnx`, from Hugging Face
  [`csukuangfj/speaker-embedding-models`](https://huggingface.co/csukuangfj/speaker-embedding-models/tree/7829dca2f727a909e19d85983779c16db91a8f98),
  revision `7829dca2f727a909e19d85983779c16db91a8f98`.
  SHA-256: `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e`.
- `eres2net-base`: `3dspeaker_speech_eres2net_base_200k_sv_zh-cn_16k-common.onnx`,
  from the same `csukuangfj/speaker-embedding-models` repository and revision
  `7829dca2f727a909e19d85983779c16db91a8f98`.
  SHA-256: `78d4730ad5a6dc1ed86914e2d76c796c6bfc6852f558dd1cbb9b16abd3c3f672`.

Downloads need no account or token. The cache is
`~/.cache/sttx/diarization/`, using those exact filenames. Only the
segmentation file and the selected embedding are downloaded. Switching models
reuses segmentation and keeps the first embedding cached; a missing selected
model is never replaced by the other model. Cached files are SHA-256 checked
before every reuse. A missing or corrupt cached file triggers reacquisition.
Downloads are staged, flushed and fsynced, then hash checked before atomic
replacement. Failed downloads leave no staging file. A valid warm cache
works without network access.

For local diarization files, pass `--diarization-model-dir DIR`. This flat
directory must contain `model.onnx` and the selected embedding filename above;
the other embedding is not required or consumed. Files are checked only for
readability and nonempty contents, without hashing or downloads. A warm cache
directory can be used directly:

```bash
sttx recording.mp4 --diarize --model-dir /path/to/asr-bundle \
  --diarization-model-dir ~/.cache/sttx/diarization
```

Combining `--model-dir` with `--diarize` requires
`--diarization-model-dir` to preserve the zero-network contract. A local
diarization directory can also be combined with cached or downloaded ASR assets.

## Choosing a speaker model and count

Start with the default `titanet-small`; `eres2net-base` is a selectable
alternative with higher measured CPU cost. Both run locally on CPU through
sherpa-onnx and use the shared segmentation file:

```bash
sttx recording.mp4 --diarize
sttx recording.mp4 --diarize --speaker-model eres2net-base -ts
sttx recording.mp4 --diarize --num-speakers 2
```

Automatic speaker counting was checked on four public samples. At the pinned
settings, `titanet-small` found the expected count on all four;
`eres2net-base` over-counted one. These samples don't establish accuracy for
other recordings. See [KNOWN-GAPS.md](KNOWN-GAPS.md) for the coverage limits.

The following costs come from one warm CLI run per condition on one machine,
using 54.8 seconds of audio. CPU time is user plus system time. Each delta is
measured against the run without diarization:

| Run | Wall seconds | Added wall seconds | CPU seconds | Added CPU seconds | Peak RSS (kB) |
| --- | --- | --- | --- | --- | --- |
| Without diarization | 10.53 | 0.00 | 12.62 | 0.00 | 999040 |
| `titanet-small` | 18.10 | 7.57 | 21.28 | 8.66 | 1000852 |
| `eres2net-base` | 29.81 | 19.28 | 33.02 | 20.40 | 1000576 |

Peak RSS is the largest process in the tree, not a sum of process memory,
and was about 1.0 GB in all three runs. These single-machine measurements
aren't performance guarantees.

`--num-speakers N` passes N to sherpa as the requested cluster count.
It's a request, not a guarantee. On recordings of 10 seconds or less, sherpa
skips clustering, so N has no effect. Longer recordings can also return a
different count: requesting 3 on the pinned roughly 55-second two-speaker
sample returned 2. sttx never alters turns to force a count.

Whenever speech was transcribed and the detected count differs, sttx still
succeeds and emits one warning, `requested N speakers but diarization found M`.
JSON logs include `requested_speakers`, `found_speakers`, and the warning
message. If no turns were found, those counts are included in the single
zero-turn warning described below. Silence keeps only `warning: no speech detected`.

## Output files

The JSON file is invariant whether or not you pass `-ts` or `--timestamp`. It is UTF-8, uses
two-space indentation, and keeps non-ASCII text unescaped. Its `text` field is
the segment text joined with single spaces. Every object in `segments` has
numeric `start` and `end` fields, rounded to two decimal places. `duration` is
also rounded to two decimal places, and segment IDs start at zero.

For example, one short transcript may be:

```json
{
  "task": "transcribe",
  "language": "auto",
  "duration": 3.2,
  "text": "Hello world.",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 3.2,
      "text": "Hello world."
    }
  ]
}
```

Without `-ts` or `--timestamp`, the matching TXT file contains one normalized non-empty
segment per line, with no trailing newline. JSON `text` remains the same segments joined
with single spaces:

```text
Hello world.
```

With `-ts` or `--timestamp`, TXT contains one normalized non-empty segment per line. Each line
uses raw segment timing rounded to milliseconds; hours are unbounded and use at
least two digits. The file has no trailing newline:

```text
[00:00:00.000 --> 00:00:03.200] Hello world.
```

`-ts` and `--timestamp` affect TXT contents only. They do not change JSON, including the
top-level `text` field or the numeric `start` and `end` fields in `segments`.

### Speaker-labelled output

With `--diarize`, each segment also has a `speaker` key after `text`:

```json
{
  "task": "transcribe",
  "language": "en",
  "duration": 3.2,
  "text": "We can да continue.",
  "segments": [
    {
      "id": 0,
      "start": 0.0,
      "end": 1.2,
      "text": "We can",
      "speaker": "SPEAKER_00"
    },
    {
      "id": 1,
      "start": 1.3,
      "end": 1.5,
      "text": "да",
      "speaker": "SPEAKER_01"
    },
    {
      "id": 2,
      "start": 1.6,
      "end": 3.2,
      "text": "continue.",
      "speaker": "SPEAKER_00"
    }
  ]
}
```

The matching plain TXT is:

```text
SPEAKER_00: We can
SPEAKER_01: да
SPEAKER_00: continue.
```

With `--diarize -ts`, TXT is:

```text
[00:00:00.000 --> 00:00:01.200] SPEAKER_00: We can
[00:00:01.300 --> 00:00:01.500] SPEAKER_01: да
[00:00:01.600 --> 00:00:03.200] SPEAKER_00: continue.
```

Both TXT forms have no trailing newline. Diarized JSON is identical with and
without `-ts`; its top-level `text` has no speaker prefixes. Without
`--diarize`, the `speaker` key is absent, never null, and the existing output
format is unchanged.

Labels start at `SPEAKER_00` and follow each speaker's first appearance in the
transcript. They stay consistent across the recording but don't identify real
people or carry over to another recording. A speaker change splits a segment,
even inside a sentence. Each word is assigned to one speaker by greatest
overlap with the detected turns; a word outside every turn takes the nearest
turn. Overlapping voices still receive one label per word.

If speech was transcribed but no turns were detected, all words receive
`SPEAKER_00` and stderr reports
`warning: no speaker turns detected; attributing all speech to SPEAKER_00`.
With `--num-speakers N`, that same warning appends
`; requested N speakers but diarization found 0`.

Silence/no speech is a successful result with `text: ""`, an empty `segments`
array, and `warning: no speech detected` on stderr. In either TXT mode, it
writes an empty TXT file.

## Development

From a source checkout, Poetry creates the project's virtual environment in
`.venv/`:

```bash
poetry install
poetry env info --path
poetry check
poetry run basedpyright
poetry run pytest -q -m "not integration"
poetry run python -m compileall -q src tests
poetry run sttx --help
poetry run sttx --version
poetry build
```

The offline suite uses fakes for native inference and does not download models.
An unfiltered `poetry run pytest` also runs the three real integration gates;
these require native packages, models/network, `ffmpeg`, `strace`, and working
Linux namespace support. `poetry.lock` remains ignored local state.

The [repository contract](tests/test_repo_contract.py) defines the approved
tracked layout. The [packaging contract](tests/test_packaging.py) checks the
exact pure-wheel inventory and dependency metadata. Models, media, run evidence,
wheels, caches, and lockfiles are not repository deliverables.

CI requires additional qualification when the speech backend or its committed
qualification record changes. See [KNOWN-GAPS.md](KNOWN-GAPS.md) for the limits
of that coverage.

## Attribution and licensing

`sttx` source code is licensed under the [GNU General Public License v3.0 only](LICENSE).
Third-party software and model assets remain subject to their own terms; see
[NOTICE.md](NOTICE.md) for attribution and primary upstream license links.
