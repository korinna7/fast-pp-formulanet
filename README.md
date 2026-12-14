# fast-pp-formulanet

[PP-FormulaNet](https://github.com/PaddlePaddle/PaddleOCR) plus-M, PaddleOCR's formula recogniser (formula image in, LaTeX out), converted to OpenVINO for CPU. In FP16 it scores the same as the original model on 476 test images. FP16 and INT8 run 2-16x faster in the Python decoder of this repository and up to 40x faster in the C++ of [snipocr-formula](https://github.com/korinna7/snipocr-formula), a Snipaste OCR add-on that uses it in production.

This repository holds:

- the conversion code that rebuilds the released model files from the Paddle weights, step by step;
- a Python reference decoder, written to be read;
- an evaluation on the public UniMER-Test images, also run on the original model for comparison.

What the conversion changes and why: [MODIFICATIONS.md](MODIFICATIONS.md). Files, rebuilding the models and reproducing the numbers: [DEVELOPMENT.md](DEVELOPMENT.md). What a model folder holds: [MODEL_FILES.md](MODEL_FILES.md).

## Compared with the original

The original is the Paddle inference model of PP-FormulaNet_plus-M run through PaddleX, the standard way to run PaddleOCR models. All numbers are on the same 476 UniMER-Test `sce` images (screen-captured formulas; the two evaluation selections of [DEVELOPMENT.md](DEVELOPMENT.md#benchmark)), on one desktop CPU (8 performance cores) under Linux.

### Accuracy

Both strings are scored after the same safe style rewrites (`\rm x` = `\mathrm{x}`, `\le` = `\leq`, spacing, `\left(` = `(`), so a formula written in another style than the label is not counted wrong.

| model | ExpRate | ExpRate <=1 | ExpRate <=3 | BLEU | edit distance |
|---|---|---|---|---|---|
| original (Paddle, FP32) | 41.0 % | 46.2 % | 62.2 % | 0.781 | 0.172 |
| this repository, FP16 | 41.0 % | 46.2 % | 62.2 % | 0.781 | 0.172 |
| this repository, INT8 | 41.6 % | 47.1 % | 62.0 % | 0.784 | 0.170 |

- ExpRate: the prediction equals the label. <=1, <=3: at most 1 or 3 LaTeX tokens differ. BLEU: BLEU-4 over the set. Edit distance: character edits divided by the longer string's length, mean over images (0 = identical).
- FP16 writes the same formula as the original on 473 of the 476 images.
- INT8 writes another text than FP16 on 140 of the 476 images, yet the totals barely move: 15 formulas become exact and 12 stop being exact.
- For orientation, on the whole `sce` subset (4,742 images, without style rewrites, as the UniMERNet paper scores): FP16 BLEU 0.703, edit distance 0.211; UniMERNet-B reports 0.626 and 0.224 ([UniMERNet paper](https://arxiv.org/abs/2404.15254), Table 5).

### Speed and memory

| runtime | weights | batch | time per image | speed-up | CPU time per image ¹ | peak RAM ² |
|---|---|---|---|---|---|---|
| original: PaddleX 3.8, Paddle 3.3 | FP32 | 1 | 1.927 s | 1.0x | 15.8 s | 1.5 GB |
| original: PaddleX 3.8, Paddle 3.3 | FP32 | 8 | 1.260 s | 1.5x | 10.2 s | 2.0 GB |
| this repository, Python decoder | FP16 | 1 | 0.810 s | 2.4x | 3.5 s | 2.0 GB |
| this repository, Python decoder | FP16 | 64 | 0.208 s | 9.3x | 1.9 s | 6.5 GB |
| this repository, Python decoder | INT8 | 1 | 0.400 s | 4.8x | 1.4 s | 1.3 GB |
| this repository, Python decoder | INT8 | 64 | 0.121 s | 16x | 0.9 s | 4.2 GB |
| snipocr-formula C++ (production) | FP16 | 64 | 0.133 s | 14x | 1.5 s | 2.9 GB |
| snipocr-formula C++ (production) | INT8 | 64 | 0.049 s | 40x | 0.5 s | 2.0 GB |

- Time per image: recognition time of all 476 images divided by 476 (preprocessing, encoder, decoding), without loading the model (PaddleX 3.3 s, ours under 1.2 s). Batch: images decoded together. Every run asked for 8 threads. The C++ prints the same text as the Python decoder for all 476 images.
- ¹ CPU time per image: CPU seconds of the whole process (all cores, model loading included) divided by the number of images, so it measures work, not waiting. PaddleX kept about 8 cores busy; our decoders use about 3-4 cores at batch 1 and 7-11 batched.
- ² Peak resident memory of the process. The Python decoder is written for clarity, not memory.
- The original ran in PaddleX's default CPU mode for this model (Paddle inference, no MKLDNN).

## Quick start

The converted plus-M folders are release assets of this repository: [`plus-M-ov.zip` (FP16) and `plus-M-ov-int8.zip` (INT8)](https://github.com/korinna7/fast-pp-formulanet/releases/latest). snipocr-formula pins the same files in its own release. The decoder needs OpenVINO, NumPy and Pillow 13 (the preprocessing matches Pillow 13's resampling bit for bit):

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
unzip plus-M-ov.zip -d plus-M-ov
unzip plus-M-ov-int8.zip -d plus-M-ov-int8
.venv/bin/python decode.py plus-M-ov formula.png                                # FP16
.venv/bin/python decode.py plus-M-ov --int8-dir plus-M-ov-int8 formula.png      # INT8
.venv/bin/python decode.py plus-M-ov --list images.txt --batch 64 -o out.txt   # many images
```

It prints one LaTeX string per image. Options and the evaluation: [DEVELOPMENT.md](DEVELOPMENT.md). What the folders hold and how their graphs are called, for other runtimes: [MODEL_FILES.md](MODEL_FILES.md).

## Converting the models yourself

`convert.py` runs every step, from the Paddle weights to an installed model folder:

```bash
python convert.py --config configs/plus-m.yaml --fp16 --install out/plus-M-ov
python convert.py --config configs/plus-m.yaml --fp16 --int8 --sce-dir <UniMER-Test sce folder> --install-int8 out/plus-M-ov-int8
```

The conversion needs its own environment, `.venv-dev` ([requirements-dev.txt](requirements-dev.txt), Paddle 3.1.0), an unmodified PaddleOCR checkout at tag `v3.2.0` and the Paddle weights: [DEVELOPMENT.md](DEVELOPMENT.md#setup).

plus-S and plus-L convert too (`configs/plus-s.yaml`, `configs/plus-l.yaml`: a KV-cache decoder with FP16 weights), but they are not ported: they have none of the plus-M work and are not evaluated. Where a port would start: [DEVELOPMENT.md](DEVELOPMENT.md#porting-plus-s-and-plus-l).

## Acknowledgements

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and [PaddleX](https://github.com/PaddlePaddle/PaddleX) (Apache-2.0): PP-FormulaNet, its weights, and the preprocessing and post-processing this decoder re-implements.
- [FahNos/pp_formula_to_onnx](https://github.com/FahNos/pp_formula_to_onnx) (Apache-2.0): the PP-FormulaNet ONNX export code in `export/fahnos/`, the starting point of this conversion.
- [UniMERNet](https://github.com/opendatalab/UniMERNet) and the [UniMER dataset](https://huggingface.co/datasets/wanderkid/UniMER_Dataset) (Apache-2.0): the decoder design PP-FormulaNet builds on, its LaTeX normalisation, and the UniMER-Test images used for evaluation and INT8 calibration.

Details, licenses and what was copied: [MODIFICATIONS.md](MODIFICATIONS.md#upstream-code-and-data).

## License

Copyright 2026 korinna7.

Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Converted model files are modified versions of PP-FormulaNet (Apache-2.0); [MODIFICATIONS.md](MODIFICATIONS.md) is the notice of the changes, and both release zips carry a short `NOTICE.md` with the Apache-2.0 `LICENSE`.
