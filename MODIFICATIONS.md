# Modifications

What this repository changes relative to the original PP-FormulaNet plus-M (the Paddle inference model as PaddleOCR / PaddleX run it), and what each change gains or costs. Effects are measured on the 476 UniMER-Test `sce` images of the [README](README.md#compared-with-the-original) unless a row says otherwise. Commands: [DEVELOPMENT.md](DEVELOPMENT.md#rebuild-the-models).

A model folder written by `convert.py` is a modified version of PP-FormulaNet. Apache-2.0 (section 4) requires modified files to carry a notice of the changes. Anyone who redistributes a model folder includes this file: sections 1, 3 and 4 list the changes to the model files.

Kinds of change: **exact** = the same tokens as before the change; **near-exact** = floating-point differences that can change a token now and then; **lossy** = a deliberate approximation.

## 1. Model graphs (plus-M)

| change | what | kind | effect |
|---|---|---|---|
| single-step decoder | The decoder is exported as one step (code from FahNos/pp_formula_to_onnx); the runtime runs the loop. | exact | Any runtime can run it; rows can be batched and stopped one by one. |
| KV cache | Self-attention keys and values of earlier tokens are passed in and out instead of recomputed. | exact | Each step computes only the new token. |
| cross-attention split | `cross_kv` computes the image's cross-attention keys and values once; `head_step` runs one step on them. | exact | Decoding 3.4 -> 1.0 ms per row and step. |
| per-layer KV inputs | `head_step` takes one key and one value input per layer instead of stacked tensors. | exact | Removes 24 `Slice` nodes that OpenVINO runs as copies; at 64 rows they cost about as much as the compute. |
| argmax in the graph | `head_step` returns the next token id instead of 50,000 logits per row. | exact | Less data out of every step. |
| FP16 weights | The IR stores the weights as FP16. | near-exact | 282 MiB of files. Same text as the original on 473 of 476 images. |

## 2. Decoding (`infer/` here, the C++ of snipocr-formula in production)

| change | what | kind | effect |
|---|---|---|---|
| batched decoding | Up to 64 images decode together; a finished row's slot takes the next image. | exact | Python 0.810 -> 0.208 s per image (FP16); same text at batch 1 and 64. |
| encoder beside the decoder | Images are encoded in a thread pool while the decoder runs. | exact | The decoder does not wait for all images. |
| stop rules | Besides the end token and the length limit: a step cap from the image width, and stops on long repeats or low token diversity. | changes only stopped rows | Ends runaway outputs early. None triggers on the 476 images. |
| preprocessing | Re-implemented with Pillow and NumPy. | exact | Same tensor as PaddleX bit for bit (Pillow 13). |
| post-processing | The original UniMER LaTeX normalisation instead of PaddleX's variant. | text format only | Removes spaces PaddleX keeps (`\mathrm{T N F}` -> `\mathrm{TNF}`, as in the labels). |

## 3. INT8 (plus-M, optional)

| change | what | kind | effect |
|---|---|---|---|
| INT8 `head_step` | Weight-only INT8 (NNCF, asymmetric). | lossy | Part of the speed-up below. |
| INT8 backbone | Weights and activations INT8 (NNCF post-training quantization), calibrated on 300 `sce` images (`configs/plus-m-calib.json`); first and last convolutions stay FP16. | lossy | Encoder about 3x faster. |
| `cross_kv` | Stays FP16 (runs once per image). | | |

With section 4: C++ 0.133 -> 0.049 s per image, files 282 -> about 140 MiB, accuracy within noise of FP16 (ExpRate 41.6 % against 41.0 %; 140 of 476 texts differ).

INT8 is an option, not the main result. The calibration images and the kept tokens of section 4 come from the `sce` subset the evaluation uses; the evaluation selections exclude them, but there is no whole-subset INT8 number. Only plus-M was calibrated, and only on screen-captured formulas.

## 4. Output tokens (INT8 `head_step` only)

| change | what | kind | effect |
|---|---|---|---|
| pruned output layer | The output layer is cut from 50,000 to the 13,494 ids of `configs/plus-m-vocab-keep.json`; the argmax maps back to the original ids. | lossy | INT8 1.20x faster on a screenshot with 37-39 formulas, 326 MB less memory, `head_step.bin` 75 -> 56 MB. 1 of 476 texts changes. |

The kept ids are those among the 16 highest logits at any step on 4,266 `sce` images outside the evaluation selections, plus the special and single-byte tokens and every id below 12,000. A token outside the set can no longer be written. Smaller sets broke real screenshots (902 ids: `\div` became `\cdot`; 4,115 ids: misspelled words in `\text{}`).

## Not done

- **plus-S and plus-L.** They convert to a KV-cache decoder with FP16 weights, but none of the other changes above was done for them, and they are not evaluated ([DEVELOPMENT.md](DEVELOPMENT.md#porting-plus-s-and-plus-l)).
- **Tried and dropped** (plus-M):
  - FP16 storage of the cross-attention keys and values (slower: OpenVINO adds conversions at every step);
  - batching several images through the encoder (no gain);
  - weight-only INT8 backbone (never reaches the end token);
  - replacing the reference-kernel `Concat` nodes of the INT8 backbone (2 % of its time).

## Upstream code and data

Our own code is under the Apache License 2.0 ([LICENSE](LICENSE)). The repository holds code and configuration only: no model weights and no dataset images.

| work | license | used here |
|---|---|---|
| [PP-FormulaNet](https://github.com/PaddlePaddle/PaddleOCR) plus-S / M / L (PaddleOCR, PaddleX) | Apache-2.0 | The converted models (weights downloaded separately). `export/kv_head.py`, `export/kv_cross_head.py`: the decoder step of `ppocr/modeling/heads/rec_unimernet_head.py` with KV cache and cross-attention split. `export/parallel_head.py`, `export/parts.py`: patches of the heads at export time. Runs on an unmodified PaddleOCR `v3.2.0` checkout. |
| [FahNos/pp_formula_to_onnx](https://github.com/FahNos/pp_formula_to_onnx) | Apache-2.0 | `export/fahnos/` (commit `2b02514`): single-step head and static-graph helpers, float64 fix, trace-safe attention masks. Changed: only the used functions, parameters instead of environment variables, English messages. Each file names its source. |
| PaddleOCR `LaTeXOCRMetric` (`ppocr/metrics/rec_metric.py`, `bleu.py`) | Apache-2.0 | `eval/latex_bleu.py`: BLEU-4 unchanged; the token edit distance counts LaTeX tokens instead of space-separated fields. |
| [PaddleX](https://github.com/PaddlePaddle/PaddleX) 3.7.2 | Apache-2.0 | `infer/pre.py`: its image preprocessing; `infer/latex.py`: its post-process. Both are ported from 3.7.2; the original-model benchmark of the README ran PaddleX 3.8.0. |
| [UniMERNet](https://github.com/opendatalab/UniMERNet) | Apache-2.0 | The decoder design; its LaTeX normalisation (`normalize_text`) in `infer/latex.py`. |
| [UniMER-Test](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) | Apache-2.0 | `sce` images for INT8 calibration, the kept-token set and the evaluation; not redistributed. |
| GPT-2 byte-level BPE byte map (OpenAI) | MIT | The byte-to-character table in `infer/latex.py`. |
