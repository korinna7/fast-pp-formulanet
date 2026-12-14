# fast-pp-formulanet: development

How the repository is laid out, how to rebuild the model files, how to run the reference decoder, and how the numbers of the README are measured. What the conversion changes and why: [MODIFICATIONS.md](MODIFICATIONS.md). What a model folder holds: [MODEL_FILES.md](MODEL_FILES.md).

## Files

Scripts to run are in the repository root; folders hold the code they import and the configuration.

```
convert.py            all conversion steps for one model size, in order
export_onnx.py        step 1: Paddle to ONNX, one part per run (backbone, kv, crosskv)
convert_ir.py         step 2: ONNX to OpenVINO IR
head_passes.py        step 3 (plus-M): graph passes on head_step (--split-kv, --argmax, --prune)
quantize_int8.py      step 4 (plus-M): INT8 (subcommands head, calib-data, backbone)
decode.py             Python reference decoder: run an installed plus-M folder on images
evaluate.py           evaluation on UniMER-Test (this decoder, or scoring another decoder's output)
evaluate_paddlex.py   the original model through PaddleX on the same images

configs/              one spec per model size, the PaddleOCR configs they use, the plus-M INT8 inputs
common/               code shared by the conversion steps
export/               Paddle to ONNX: the decoder heads (KV cache, cross-attention split), export checks
  fahnos/             export code copied from FahNos/pp_formula_to_onnx
ir/                   OpenVINO only: IR conversion, graph passes, INT8
infer/                the reference decoder
eval/                 scoring, the evaluation run, the evaluation sets

MODEL_FILES.md        the model-file contract: what a model folder holds
requirements.txt      running the models: decode.py, evaluate.py
requirements-dev.txt  the conversion environment
PaddleOCR/            PaddleOCR v3.2.0 checkout (see Setup), git-ignored
weights/, work/       Paddle weights and conversion output, git-ignored
```

## Setup

- The conversion has its own environment, [requirements-dev.txt](requirements-dev.txt) (Paddle 3.1.0 CPU, paddle2onnx 2.1.0, OpenVINO, NNCF, the imports of PaddleOCR's export path). Do not upgrade Paddle: the export depends on how this version traces the model.

  ```bash
  uv venv --python 3.12 .venv-dev
  uv pip install --python .venv-dev -r requirements-dev.txt
  source .venv-dev/bin/activate
  ```

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) at tag `v3.2.0`, in `PaddleOCR/` (or `PPF_PADDLEOCR_DIR`). The export code that adapts its formula head ([FahNos/pp_formula_to_onnx](https://github.com/FahNos/pp_formula_to_onnx)) is in `export/fahnos/`. The scripts warn when the checkout is not at `v3.2.0`.

  ```bash
  git clone --depth 1 -b v3.2.0 https://github.com/PaddlePaddle/PaddleOCR PaddleOCR
  ```

- The Paddle model folder `PP-FormulaNet_plus-<S|M|L>/` with `inference.yml` and the training weights `pretrained.pdparams`, in `weights/` (or `PPF_WEIGHTS_DIR`). `--weights FILE` overrides the weights file. plus-M:

  ```bash
  hf download PaddlePaddle/PP-FormulaNet_plus-M --local-dir weights/PP-FormulaNet_plus-M
  curl -L -o weights/PP-FormulaNet_plus-M/pretrained.pdparams \
    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-FormulaNet_plus-M_pretrained.pdparams
  ```

## Rebuild the models

`convert.py` runs every step for one size and installs a complete model folder:

```bash
python convert.py --config configs/plus-m.yaml --fp16 --install out/plus-M-ov
python convert.py --config configs/plus-m.yaml --fp16 --int8 --sce-dir <sce png folder> \
    --install-int8 out/plus-M-ov-int8     # FP16 steps again, then the INT8 copy
```

- `--install DIR` copies the finished IR files into DIR and writes `vocab.tsv` and `model.json` from the model's `inference.yml` (next to the weights, or `--inference-yml`).
- `convert.py` runs the steps below in order and stops at the first failure.
- `--parts` picks the parts. Default from the config: plus-M `backbone,crosskv`, plus-S / plus-L `backbone,kv`.
- `--int8` covers only the parts converted in the same run: the INT8 head with `crosskv`, the backbone with `backbone`.

Intermediate files go to `work/` (ONNX in `work/onnx/plus-M/`, IR in `work/plus-M/`). In this environment a rebuild is deterministic, and its FP16 `.bin` files and INT8 `head_step.bin` equal the released ones byte for byte (`.xml` files differ only in generated node names).

### Steps one by one

Run one step alone to debug or check it.

```bash
python export_onnx.py --config configs/plus-m.yaml --part backbone   # backbone.onnx (+ head_fixed.onnx, no KV cache)
python export_onnx.py --config configs/plus-m.yaml --part crosskv    # cross_kv.onnx + head_step.onnx
python export_onnx.py --config configs/plus-m.yaml --part kv         # head_kv_fixed.onnx: one-graph head, slower fallback
python convert_ir.py --config configs/plus-m.yaml --part backbone --fp16
python convert_ir.py --config configs/plus-m.yaml --part crosskv --fp16
```

- The `kv` and `crosskv` exports decode a few tokens and compare (KV cache against full decode, ONNX Runtime against Paddle); they exit non-zero on a mismatch.
- Overrides: `export_onnx.py --weights FILE --out DIR`, `convert_ir.py --onnx-dir DIR --out DIR`.

### INT8 (plus-M)

- `head_step`: weight-only INT8, no calibration. Keep `--variants head`: weight-only INT8 on the backbone never reaches the end token.
- `backbone`: full INT8, calibrated on 300 `sce` images of UniMER-Test (`hf download wanderkid/UniMER_Dataset UniMER-Test.zip --repo-type dataset`, Apache-2.0). `calib-data --ids configs/plus-m-calib.json` takes the ids the released backbone was calibrated on (none of them in the evaluation sets); `convert.py` passes them. Without `--ids` it draws a seeded random set (`--exclude eval/sets/*.json` keeps the evaluation images out).
- `cross_kv`: no INT8 copy; a runtime uses the FP16 file.

```bash
python quantize_int8.py head --ir-dir work/plus-M/ir_fp16 --modes asym --variants head
python quantize_int8.py calib-data --ids configs/plus-m-calib.json --sce-dir <sce png folder> --out work/plus-M/q8data
python quantize_int8.py backbone --ir work/plus-M/ir_fp16/backbone.xml --variant ignore --preset performance --suffix ignore_perf
```

Results: `work/plus-M/ir_int8w/head_asym/head_step.*` and `work/plus-M/ir_int8full/ignore_perf/backbone.*`.

### Head passes (plus-M)

`convert.py` runs the passes `configs/plus-m.yaml` lists on `head_step`: `--split-kv --argmax` for FP16, `--split-kv --prune` for INT8 (what they do: [MODIFICATIONS.md](MODIFICATIONS.md), sections 1 and 4). They edit the IR and keep INT8 weights as they are. `--prune` stops on a keep file of another vocabulary size, or when an id of `--require-ids` (2, the end token) is not kept.

```bash
python head_passes.py --split-kv --argmax --in-dir work/plus-M/ir_fp16 --out-dir work/plus-M/ir_fp16_final --copy-others
python head_passes.py --split-kv --prune configs/plus-m-vocab-keep.json --require-ids 2 --in-dir work/plus-M/ir_int8w/head_asym --out-dir work/plus-M/ir_int8_head_final --copy-others
```

## Reference decoder

`decode.py` runs an installed plus-M folder on whole images and prints one post-processed LaTeX string per image. It is a readable second implementation of the decoder in the C++ of snipocr-formula, and both give the same text on all 476 evaluation images (FP16 and INT8, batch 1 and 64). It imports only NumPy, OpenVINO and Pillow.

```bash
python decode.py plus-M-ov a.png b.png
python decode.py plus-M-ov --int8-dir plus-M-ov-int8 --list images.txt -o out.txt --json out.json
```

- `--int8-dir`: the INT8 `backbone` and `head_step` replace the FP16 ones.
- `--list`: one image path per line, relative to the list file.
- `--json`: adds the raw text, token ids, steps and stop reason.
- `--batch N`: decodes N images together (default 1).
- `--threads` defaults to 8. `--help` lists the stop-rule options (MODIFICATIONS.md, section 2).

## Porting plus-S and plus-L

plus-S and plus-L are not ported. `convert.py` already exports them (KV-cache head, FP16).

- **plus-L:** porting should mostly be configuration. It has the same decoder as plus-M with other sizes (8 decoder layers, 768x768 input, encoder width 1024).
- **plus-S:** it also needs its 3-token step (`export/parallel_head.py`) in the cross-attention split and in the decoder.
- **INT8:** each size needs its own calibration; `ir/calib_data.py` is written for plus-M.

The files to start from: `configs/plus-m.yaml`, `export/kv_cross_head.py`, `head_passes.py`, `infer/engine.py`.

## Benchmark

How to reproduce the README numbers. `evaluate.py` decodes the evaluation images with the reference decoder and scores them; `evaluate_paddlex.py` runs the original model on the same images.

The evaluation uses two selections of UniMER-Test `sce` images, `holdout285` and `set2_191` (476 images; ids and length tiers in [eval/sets/](eval/sets)), and none of them is an INT8 calibration image. At this size 1-2 points of ExpRate are noise. Prediction and label both go through the same LaTeX post-process first (`unimer_post`, [infer/latex.py](infer/latex.py)). The canonical scores also apply the same safe style rewrites to both strings ([eval/canon.py](eval/canon.py)). Token edits (ExpRate <=1, <=3) count LaTeX tokens, not space-separated fields.

### Get the data

```bash
hf download wanderkid/UniMER_Dataset UniMER-Test.zip --repo-type dataset --local-dir DATA
unzip DATA/UniMER-Test.zip -d DATA/unimer-test
```

`--unimer-test` takes the folder that holds `sce/` (images `NNNNNNN.png`) and `sce.txt` (the label of image n on line n, 0-based).

### Run

In the environment of [requirements.txt](requirements.txt):

```bash
python evaluate.py --model-dir plus-M-ov --unimer-test UNIMER_TEST --out OUT                             # FP16
python evaluate.py --model-dir plus-M-ov --int8-dir plus-M-ov-int8 --unimer-test UNIMER_TEST --out OUT   # INT8
```

- **Options:**
  - `--set holdout285|set2_191|all` (repeatable). The default is both selections; `all` is the 4,742 `sce` images.
  - `--batch` (default 64), `--threads` (default 8), and `--limit N` for a smoke test.
- **Time:** about 1.5 minutes for both selections in FP16 and 1 minute in INT8, on 8 threads. `all` takes about 15 minutes.
- **Output, per set:**
  - `<set>_<config>.json`: metadata, the summary and one row per image;
  - `<set>_<config>.txt`: one prediction per line;
  - `summary_<config>.md`: the metric table, raw and canonical.

### The original model

`evaluate_paddlex.py` runs the Paddle inference model of `PP-FormulaNet_plus-M` through PaddleX 3.8.0 with its defaults (the thread count aside). The preprocessing and post-processing of `infer/` are ported from PaddleX 3.7.2. `evaluate.py --preds` then scores the result like the decoder's output. It needs its own environment, without OpenVINO:

```bash
uv venv --python 3.12 .venv-paddlex
uv pip install --python .venv-paddlex "paddlex[ocr]==3.8.0" paddlepaddle==3.3.1 opencv-contrib-python
.venv-paddlex/bin/python evaluate_paddlex.py --model-dir PP-FormulaNet_plus-M --unimer-test UNIMER_TEST --out OUT_PX
python evaluate.py --unimer-test UNIMER_TEST --out OUT_SCORED \
    --set holdout285 --preds OUT_PX/holdout285_paddlex.json --set set2_191 --preds OUT_PX/set2_191_paddlex.json --config paddlex
```

`--batch` defaults to 1 (PaddleX's default) and `--threads` to 8. One image runs before the timing starts.

### How the speed is measured

The README's speed table comes from one run per row, one run at a time on an otherwise idle machine. Every run asked for 8 threads.

- **Original:** `evaluate_paddlex.py --batch 1` and `--batch 8`.
- **Python decoder:** `evaluate.py --batch 1` and `--batch 64`, FP16 and INT8.
- **C++:** `snipocr --formula-list` of snipocr-formula with `SNIPOCR_PLUSM_THREADS=8` (default batch 64), FP16 and `--fast`.

Time per image is the logged recognition time (without model loading) over both selections, divided by 476. CPU time and peak RAM come from `/usr/bin/time -v`.

## Case study: why plus-M and not UniRec-0.1B

UniRec-0.1B (`topdu/unirec_0_1b_onnx`, about 134M parameters) reads text and formulas with one encoder-decoder model. We checked whether it would be a better model to convert than plus-M.

Its official ONNX export was converted to OpenVINO FP16 and INT8 and compared with the plus-M files of this repository on one CPU (OpenVINO 2026.4.1, 8 threads). plus-M was timed in snipocr-formula (C++, up to 64 rows decoded together), UniRec in a Python loop (3-4 % overhead). plus-M stays the model of this repository.

| | plus-M | UniRec-0.1B |
|---|---|---|
| normalised character edit, UniMER-Test `spe` / `cpe` / `hwe`, 300 random images each (FP16 / ONNX FP32) | 0.064 / 0.083 / 0.113 | 0.148 / 0.215 / 0.274 |
| UniMER-Test `sce`, 476 images: BLEU (mean of per-image BLEU); ExpRate after the same LaTeX style rewrite on both sides | 0.639; 41.0 % | 0.532; 34.7 % |
| formulas read exactly, 82 crops from snipocr's formula detector on real screenshots (private set) | 75 | 49 |
| 38 short crops of one page (private set), INT8: time, peak RSS | 1.6 s, 1.0 GB | 2.6 s, 0.5 GB; 1.05 s in same-size batches |
| 40 long formulas (`cpe`), INT8: time | 11.4 s | 27.9 s; 22.1 s in same-size batches |
| model files, FP16 / INT8 | 282 / 137 MiB | 260 / 131 MiB |

The BLEU of 0.639 is the mean of per-image BLEU, as the row says; the 0.781 in the README is BLEU-4 over the whole set of the same 476 images.

UniRec needs about half the memory, and given a whole screenshot of plain paragraphs it reads the text and the inline formulas in one pass. As a formula recogniser it is less accurate on every subset, most of all on long formulas, and it writes some formulas as plain text (`S(1018)` for `S(10^{18})`).
