# Integration Test Guidance

## OVERVIEW

This directory holds three `@pytest.mark.integration` evidence gates. They
exercise current native bindings, real model assets, and network behavior.

`test_binding_contract.py` covers native ASR/VAD bindings and both diarization
configurations. `test_real_pipeline.py` is the full CLI pipeline gate.
`test_timing_qualification.py` owns timing qualification. Each produces
observed evidence and must keep its assertions tied to those facts.

## WHERE TO LOOK

- `test_binding_contract.py` owns the indivisible binding probe and its typed
  evidence schema.
- `test_real_pipeline.py` owns the end-to-end gate, artifact lifecycle, and
  final evidence publication.
- `real_pipeline_runner.py` owns isolated environment setup and subprocess
  execution, including `strace` and `unshare` availability barriers.
- `real_pipeline_diarization.py` shares pinned fixture downloads, speaker
  pattern and asset identity checks between the binding and pipeline gates.
  It also owns the diarized CLI probes, resource measurements, and native
  worker stamping helper.
- `real_pipeline_signals.py` and `real_pipeline_signal_process.py` own the
  SIGINT and SIGTERM probes at HF acquisition (`hf`), Silero staging (`silero`),
  cancellable acquisition (`cancellable_acquisition`), native decode
  (`native_decode`), diarization asset staging (`diarize_assets`), and native
  diarization (`diarize`).
- `real_pipeline_artifacts.py` owns paths, hashes, manifests, bundle copies,
  and atomic task evidence writes.
- `real_pipeline_evidence_contract.py` rejects malformed or false-positive
  full-pipeline evidence; update its focused tests with contract changes.

## CONVENTIONS

- Keep cold and warm cache roots isolated under the test temporary directory.
  Asset paths must remain inside the recorded test-owned HF and sttx cache roots.
- Preserve `strace` and `unshare` barriers. They prove the tested subprocess
  crosses the real network and process boundaries, rather than merely invoking
  a local helper.
- Capture evidence as typed `JsonValue` mappings. Record asset paths, resolved
  paths, sizes, SHA-256 values, model repository and commit, and environment
  identity from the live run.
- Cold and warm evidence must have identical runtime asset identity for encoder,
  decoder, joiner, tokens, Silero, and the selected diarization files. Test
  both `titanet-small` and `eres2net-base`; switching must preserve the
  segmentation file's inode and mtime and retain the first embedding.
  Write identity output atomically through the existing staging, fsync, and
  `os.replace` paths.
- Signal probes must cover both signals at all six phases: `hf`, `silero`,
  `cancellable_acquisition`, `native_decode`, `diarize_assets`, and `diarize`. HF
  requires live partial runtime data and missing finals, Silero requires a nonempty `.tmp`
  staging file, and native decode requires proof that the signal arrived while the
  native call was executing: the child stamps the machine-wide monotonic clock at
  native entry and again in a finally clause at native return, the parent stamps it
  right after delivery, entry < sent < return must hold, and the interval must
  cover at least half of an unsignalled control decode of the same media. A Python handler
  only runs once the native call returns, so neither an elapsed duration nor the
  ordering alone proves overlap; the control comparison closes the window between
  the entry stamp and the native call itself. Cancellable acquisition requires the
  CONNECT target to match the Silero host and port, the driver to be live at that
  barrier, exactly one reported staging path whose basename starts with
  `.silero_vad.onnx.` and ends with `.tmp`, and no staging files reported after
  cancellation.
- `diarize_assets` requires a nonempty staging file before delivery and no
  final or staging file afterwards. Native `diarize` uses a separate proof:
  an unsignalled control records entry and return stamps; an interrupted
  worker has entry < sent, no return stamp, exit 130 or 143 within 5 seconds,
  empty stdout, no outputs or temporary WAV, and no surviving worker PID.
- The optional CLI `diarize` stage follows recognizer/VAD construction and
  precedes transcription. Its inference runs in a spawned worker. The signed
  timing record binds that code through the backend fingerprint only; real
  diarization behavior and costs are separate binding/pipeline evidence.
- Keep the explicit `# noqa: SIZE_OK` markers on the two gate modules. Each
  marks an indivisible external compatibility probe with helpers split out.

## ANTI-PATTERNS

- Don't replace real assets, native calls, downloads, tracing, or signals with
  mocks in any marked gate.
- Don't run diarization inference in the CLI process. Keep production worker
  isolation intact when testing cancellation and invalid native models.
- Don't reuse a developer cache, accept bookkeeping files as HF partials, or
  publish evidence before `assert_todo10_contract` accepts it.
- Don't weaken cleanup receipts, post-signal manifest comparisons, or atomic
  evidence output to make flaky external behavior appear successful.
