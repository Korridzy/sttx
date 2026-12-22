# Third-Party Notices

`sttx` combines the following upstream software, model, and model-conversion
artifacts. Their terms remain separate from the GPL-3.0-only license that applies
to `sttx` source code.

## sherpa-onnx

The Python ASR/VAD and diarization integration uses **sherpa-onnx** by k2-fsa. The upstream
repository identifies the project and displays an Apache-2.0 license:

- Project: https://github.com/k2-fsa/sherpa-onnx
- License: https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE

## Silero VAD

The `silero_vad.onnx` asset is Silero VAD, distributed by sherpa-onnx. Silero's
upstream repository displays the MIT license; retain the upstream notice when
redistributing the asset:

- Project: https://github.com/snakers4/silero-vad
- License: https://github.com/snakers4/silero-vad/blob/master/LICENSE
- sherpa-onnx release tag carrying the asset:
  https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models
- Direct asset URL:
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx

The exact terms bundled with a particular release asset should be checked
against the accompanying upstream notices.

## NVIDIA Parakeet TDT 0.6B v3

The acoustic model is **NVIDIA Parakeet TDT 0.6B v3**. NVIDIA's model card
states that its governing terms are CC BY 4.0:

- Model card: https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3
- License: https://creativecommons.org/licenses/by/4.0/

## Converted ONNX/int8 repository

The flat ONNX/int8 files are obtained from the converted Hugging Face
repository **csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8**:

- Repository: https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8

That repository page does not expose separate license metadata. Do not treat
the conversion repository as NVIDIA-authored or assign it CC BY 4.0 solely from
its identity; consult the repository's own notices together with the NVIDIA
model-card terms.

## pyannote segmentation-3.0

The shared diarization segmentation asset, `model.onnx`, is converted from
**pyannote segmentation-3.0**. The converted ONNX repository's LICENSE file
contains the MIT license text with **Copyright (c) 2022 CNRS**. Retain that
notice and license text when redistributing the asset:

- Upstream model card: https://huggingface.co/pyannote/segmentation-3.0
- Converted repository: https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0
- License at the pinned conversion revision:
  https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/blob/9403a6902bb58e3d5ae8c7e77c3422de279db2e0/LICENSE

## NVIDIA TitaNet-small

The default speaker embedding asset, `nemo_en_titanet_small.onnx`, is a
conversion of **NVIDIA TitaNet-small**. NVIDIA's model card places the model
under the NeMo Toolkit license, Apache-2.0:

- Model card: https://catalog.ngc.nvidia.com/orgs/nvidia/teams/nemo/models/titanet_small
- License: https://www.apache.org/licenses/LICENSE-2.0

## 3D-Speaker ERes2Net-base

The alternative speaker embedding asset,
`3dspeaker_speech_eres2net_base_200k_sv_zh-cn_16k-common.onnx`, is from
**3D-Speaker ERes2Net-base**. Its ModelScope card states Apache License 2.0:

- Model card: https://www.modelscope.cn/models/iic/speech_eres2net_base_200k_sv_zh-cn_16k-common
- Project: https://github.com/modelscope/3D-Speaker
- License: https://www.apache.org/licenses/LICENSE-2.0

## Converted speaker embedding repository

Both speaker embedding ONNX files are obtained from Hugging Face
**csukuangfj/speaker-embedding-models** at revision
`7829dca2f727a909e19d85983779c16db91a8f98`:

- Repository: https://huggingface.co/csukuangfj/speaker-embedding-models

That repository carries no license metadata of its own. Don't treat the
conversion repository as NVIDIA-authored or assign one license to all its
files solely from its identity. Consult the repository's own notices together
with the NVIDIA and ModelScope model-card terms for the selected asset.
