# Models: the toxicity classifier

`toxic-bert/` holds the classifier the symbolic-reasoning module's grounding
([grounding.py](../grounding.py)) scores the candidate's utterances with:
[unitary/toxic-bert](https://huggingface.co/unitary/toxic-bert), the model
behind Detoxify's `original` variant, as an ONNX graph. It runs on ONNX
Runtime, with no PyTorch and no download at run time.

| File | What it is | In git |
|---|---|---|
| `toxic-bert/model.onnx` | the network and its weights, 438 MB | no |
| `toxic-bert/tokenizer.json` | the vocabulary and the rules that split text into tokens | yes |
| `toxic-bert/config.json` | the label map: toxic, severe_toxic, obscene, threat, insult, identity_hate | yes |
| `toxic-bert.sha256` | the SHA-256 of each of the three, as `shasum -a 256` writes them | yes |

The grounding loads the folder only after every file listed in the manifest
matched its hash; a file that does not match is refused. None of the files
can execute code when loaded: an ONNX file is a graph of standard operators
(this one uses `MatMul`, `LayerNormalization`, `Softmax`, `Erf` and the like,
opset 18), the other two are JSON.

Another folder can be given with `--toxicity-model DIR`; its manifest is
expected next to it as `DIR.sha256`.

## Getting `model.onnx`

It is not in the repository (too large for git). It is published as the asset
`toxic-bert-model.onnx` of the repository's `models` release — a release of
its own, not tied to a code version, so its URL stays the same across tags
(`MODEL_URL` in [grounding.py](../grounding.py)). When the file is missing
from this folder, the grounding fetches it from there on first use and keeps
it only if it matches the manifest; a file that does not match is deleted and
refused. To check by hand, or after exporting it yourself (which gives the
same file):

```bash
cd ai_interviewer/models/toxic-bert
shasum -a 256 -c ../toxic-bert.sha256
```

Publishing a new export means attaching the new file to the `models` release
and updating `toxic-bert.sha256` in the same change.

## How the files were made

Exported once from the model's Hub repository at a fixed revision, in a
throwaway environment that is deleted afterwards — the only step that runs
PyTorch and Transformers:

```bash
conda create -n toxic-export python=3.12 -y && conda activate toxic-export
pip install "optimum[onnx]" onnxruntime torch
python -c "from huggingface_hub import snapshot_download; snapshot_download(
    'unitary/toxic-bert', revision='4d6c22e74ba2fdd26bc4f7238f50766b045a0d94',
    local_dir='toxic-bert-src',
    allow_patterns=['config.json', 'model.safetensors', 'tokenizer_config.json', 'vocab.txt', 'special_tokens_map.json'])"
optimum-cli export onnx --model toxic-bert-src --task text-classification ai_interviewer/models/toxic-bert
cd ai_interviewer/models/toxic-bert
rm special_tokens_map.json tokenizer_config.json vocab.txt   # superseded by tokenizer.json
shasum -a 256 model.onnx tokenizer.json config.json > ../toxic-bert.sha256
conda deactivate && conda env remove -n toxic-export -y
```

The revision is the commit the model has had since March 2024. The source is
loaded from `safetensors` (a data format), never from a pickle. The export
was checked by comparing the ONNX model's outputs with the source model's on
sample sentences (they agree to about 1e-7) and by `onnx.checker`.

The exported files are made with optimum 2.1.0, transformers 4.57.6, torch
2.15.0 and onnx 1.23.2 (opset 18).

## License

unitary/toxic-bert is released under the Apache License 2.0 by
[Unitary](https://www.unitary.ai/); the exported files are a format
conversion of its weights and tokenizer, made with the tools named above,
and carry the same license: [LICENSE-toxic-bert](LICENSE-toxic-bert).
