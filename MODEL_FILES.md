# plus-M model files

Version 1 of the model-file contract: what a converted plus-M folder holds and how its graphs are called, so that any runtime can run it. Two runtimes implement it: [decode.py](decode.py) (the Python reference) and the C++ of [snipocr-formula](https://github.com/korinna7/snipocr-formula).

`model.json` carries the version as `contract`. A runtime refuses a version newer than the one it implements; a folder without the key is version 1.

## Folders

| folder | files | written by |
|---|---|---|
| FP16 (`plus-M-ov`) | `backbone`, `cross_kv`, `head_step` (`.xml` + `.bin`), `vocab.tsv`, `model.json` | `convert.py --install DIR` |
| INT8 (`plus-M-ov-int8`) | `backbone`, `head_step` (`.xml` + `.bin`) | `convert.py --int8 --install-int8 DIR` |

The released zips of both folders also hold `NOTICE.md` (the files are a modified PP-FormulaNet) and `LICENSE` (Apache-2.0); a runtime ignores them.

A runtime given both folders takes `backbone` and `head_step` from the INT8 folder and `cross_kv`, `vocab.tsv` and `model.json` from the FP16 folder.

## model.json

A flat JSON object, written from the Paddle model's `inference.yml`.

| key | meaning |
|---|---|
| `model` | `Global.model_name`, informational |
| `contract` | version of this contract (1) |
| `input_size` | `[h, w]` of the preprocessed image (`[384, 384]`) |
| `bos_id`, `eos_id`, `pad_id` | ids of `<s>`, `</s>`, `<pad>` |
| `special_max_id` | ids `0..special_max_id` are added tokens; they are dropped from the text |
| `max_new` | upper bound of generated tokens per image (`max_seq_len`) |
| `preprocess` | `unimernet`: the PaddleX UniMERNet image preprocessing ([infer/pre.py](infer/pre.py)) |
| `postprocess` | `unimer_latex`: byte-level BPE decoding plus the UniMER LaTeX post-process ([infer/latex.py](infer/latex.py)) |

The structure (layers, heads, widths, vocabulary size) is not in `model.json`: a runtime reads it from the graph shapes below.

## vocab.tsv

UTF-8. A first line `# n=<vocabulary size>`, then one `id<TAB>token` line per id in ascending order. In the token, `\\`, `\n` and `\t` are escaped. Tokens are byte-level BPE pieces (GPT-2 byte map).

## Graphs

Symbols: B images, R decode rows, N encoder positions (144), E encoder width (2048), L decoder layers (6), H heads (16), D head width (32), S past length.

| graph | inputs | outputs |
|---|---|---|
| `backbone` | `image` f32 `[B, 3, h, w]` (preprocessed, three equal channels) | output 0: f32 `[B, N, E]` |
| `cross_kv` | `encoder_outputs` f32 `[B, N, E]` | `cross_kv` f32 `[B, L, 2, H, N, D]` (index 0 = K, 1 = V) |
| `head_step` | see below | `next_token_ids` i64 `[R]`, `new_kv` f32 `[R, L, 2, H, 1, D]` |

`head_step` runs one decoder step for R rows. Inputs, by name:

- `decoder_input_ids` i64 `[R, 1]`: the row's last token (`bos_id` at the first step).
- `position_ids` i64 `[R, 1]`: the number of tokens already in the row's past (0 at the first step).
- `self_mask` f32 `[R, S + 1]`: 0 = attend, -1e9 = hidden. Columns `0..S-1` are the past slots, column S is the current token. A row of length P sees its slots `0..P-1`; slots `P..S-1` are padding and hidden.
- `cross_k_<l>`, `cross_v_<l>` f32 `[R, H, N, D]`, l = 0..L-1: the row's planes of `cross_kv`.
- `past_k_<l>`, `past_v_<l>` f32 `[R, H, S, D]`: the row's earlier `new_kv` entries, left-aligned (step t at slot t).

The IR also carries the paddle2onnx names of `position_ids` and `self_mask` (`p2o.pd_op.cast.1.0`, `p2o.pd_op.cast.2.0`).

Outputs:

- `next_token_ids`: the greedy next token (the argmax is inside the graph). For the INT8 `head_step`, whose output layer is pruned, the ids are already mapped back to the full vocabulary.
- `new_kv`: this step's self-attention K/V. The runtime writes it into slot `position_ids` of the row's past.

Decoding stops at `eos_id` or after `max_new` tokens. Further stop rules (length caps, repetition cuts) belong to the runtime; the reference ones are in [infer/engine.py](infer/engine.py).

## Exactness

The float results, and so now and then a token, change with the past's padded length S. The reference decoder and snipocr-formula pad S to a multiple of 32, also for a single row, and give the same text.

## Versions

| version | change |
|---|---|
| 1 | first written version (2026-12-11); the layout of the plus-M files since 2026-12-07 |
