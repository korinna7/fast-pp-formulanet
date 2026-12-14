"""Decode checks of the ONNX export: greedy decodes in Paddle (dygraph) and ONNX Runtime, compared token for token."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import paddle

from .kv_head import empty_past


def decode_nokv_same_decoder(kv, enc, n_steps: int, eos: int = 2) -> list[int]:
    """Full-prefix decode on the same decoder (no cache) as the single-step KV head."""
    ids = paddle.zeros([1, 1], dtype="int64")
    toks = [0]
    encoder_hidden = enc
    if hasattr(kv, "enc_to_dec_proj"):
        encoder_hidden = kv.enc_to_dec_proj(enc).cast("float32")
    for _ in range(n_steps):
        attn = paddle.ones_like(ids)
        out = kv.decoder(
            input_ids=ids,
            attention_mask=attn,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=None,
            inputs_embeds=None,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=False,
            past_key_values=None,
            return_dict=True,
        )
        logits = out.logits[:, -1, :]
        nxt = int(paddle.argmax(logits, axis=-1).reshape([-1])[0])
        toks.append(nxt)
        ids = paddle.concat([ids, paddle.to_tensor([[nxt]], dtype="int64")], axis=1)
        if nxt == eos:
            break
    return toks


def decode_kv(kv, enc, n_steps: int, eos: int = 2) -> list[int]:
    """Greedy decode with KvStaticHead."""
    past = empty_past(kv, past_len=0)
    toks = [0]
    for _ in range(n_steps):
        step_ids = paddle.to_tensor([[toks[-1]]], dtype="int64")
        logits, past = kv(step_ids, enc, past)
        nxt = int(paddle.argmax(logits, axis=-1).reshape([-1])[0])
        toks.append(nxt)
        if nxt == eos:
            break
    return toks


def ort_decode_kv(onnx_path: Path, kv, enc, n_steps: int, eos: int = 2) -> list[int]:
    """Greedy decode of an exported single-step KV head with ONNX Runtime."""
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    print("ort inputs", [(i.name, i.shape) for i in sess.get_inputs()], flush=True)
    print("ort outputs", [(o.name, o.shape) for o in sess.get_outputs()], flush=True)

    enc_np = enc.numpy()
    past = np.zeros((1, kv.n_layers, 2, kv.n_heads, 0, kv.head_dim), np.float32)
    ort_toks = [0]
    inames = [i.name for i in sess.get_inputs()]
    for _ in range(n_steps):
        feeds = {
            "decoder_input_ids": np.array([[ort_toks[-1]]], np.int64),
            "encoder_outputs": enc_np,
            "past_kv": past,
        }
        outs = sess.run(None, {k: feeds[k] for k in inames if k in feeds})
        logits, past = outs[0], outs[1]
        nxt = int(np.argmax(logits, axis=-1).reshape(-1)[0])
        ort_toks.append(nxt)
        if nxt == eos:
            break
    return ort_toks


def next_tokens_parallel(logits, parallel: int):
    nxt = paddle.argmax(logits, axis=-1).reshape([-1]).cast("int64")
    if int(nxt.size) > parallel:
        nxt = nxt[-parallel:]
    return nxt


def decode_nokv_parallel(head, enc, n_steps: int, parallel: int = 3, eos: int = 2) -> list[int]:
    """Full-prefix greedy decode for a parallel-step head without KV cache."""
    ids = paddle.zeros([1, parallel], dtype="int64")
    toks = [0] * parallel
    for _ in range(n_steps):
        logits = head(ids, enc)
        nxt = next_tokens_parallel(logits, parallel)
        toks.extend(int(x) for x in nxt.tolist())
        ids = paddle.concat([ids, nxt.reshape([1, -1])], axis=1)
        if eos in [int(x) for x in nxt.tolist()]:
            break
    return toks


def decode_kv_parallel(kv, enc, n_steps: int, parallel: int = 3, eos: int = 2) -> list[int]:
    """Greedy decode with KvParallelStaticHead."""
    past = empty_past(kv, past_len=0)
    toks = [0] * parallel
    step_ids = paddle.zeros([1, parallel], dtype="int64")
    for _ in range(n_steps):
        logits, past = kv(step_ids, enc, past)
        nxt = next_tokens_parallel(logits, parallel)
        toks.extend(int(x) for x in nxt.tolist())
        step_ids = nxt.reshape([1, -1])
        if eos in [int(x) for x in nxt.tolist()]:
            break
    return toks


def ort_decode_kv_parallel(
    onnx_path: Path, kv, enc, n_steps: int, parallel: int = 3, eos: int = 2
) -> list[int]:
    """Greedy decode of an exported parallel-step KV head with ONNX Runtime."""
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    past = np.zeros((1, kv.n_layers, 2, kv.n_heads, 0, kv.head_dim), np.float32)
    ort_toks = [0] * parallel
    step = np.zeros((1, parallel), np.int64)
    enc_np = enc.numpy()
    inames = [i.name for i in sess.get_inputs()]
    for _ in range(n_steps):
        feeds = {
            "decoder_input_ids": step,
            "encoder_outputs": enc_np,
            "past_kv": past,
        }
        outs = sess.run(None, {k: feeds[k] for k in inames if k in feeds})
        logits, past = outs[0], outs[1]
        nxt = np.argmax(logits, axis=-1).reshape(-1).astype(np.int64)
        if nxt.size > parallel:
            nxt = nxt[-parallel:]
        ort_toks.extend(int(x) for x in nxt.tolist())
        step = nxt.reshape(1, -1)
        if eos in [int(x) for x in nxt.tolist()]:
            break
    return ort_toks


def single_graph_decode(kv, enc, n_steps: int, eos: int = 2):
    """Single-graph KV greedy decode returning (tokens, per_step_logits)."""
    past = empty_past(kv, past_len=0)
    toks, logs = [0], []
    for _ in range(n_steps):
        lg, past = kv(paddle.to_tensor([[toks[-1]]], dtype="int64"), enc, past)
        logs.append(lg.numpy()[0])
        toks.append(int(np.argmax(logs[-1])))
        if toks[-1] == eos:
            break
    return toks, logs


def step_decode_rows(
    cross, step, encs, start_steps, n_steps, rng, run_cross, run_step, eos: int = 2, neg: float = -1e9
):
    """Greedy decode of len(encs) rows in ONE batch whose rows start at different batch
    steps (start_steps[i]); each row's own cache is left-aligned in a padded past filled
    with random garbage. Returns per-row (tokens, logits)."""
    B = len(encs)
    L, H, D = step.n_layers, step.n_heads, step.head_dim
    ck = np.concatenate([run_cross(e) for e in encs], axis=0)  # [B,L,2,H,N,D]
    cap = max(start_steps) + n_steps + 2
    past = rng.standard_normal((B, L, 2, H, cap, D)).astype(np.float32) * 3.0
    own = [0] * B  # tokens in each row's cache
    toks = [[0] for _ in range(B)]
    logs = [[] for _ in range(B)]
    done = [False] * B
    for t in range(max(start_steps) + n_steps):
        live = [i for i in range(B) if t >= start_steps[i] and not done[i]]
        if not live:
            break
        S = max(own[i] for i in live) + int(rng.integers(0, 3))  # sometimes extra padding
        ids = np.array([[toks[i][-1]] for i in live], np.int64)
        pos = np.array([[own[i]] for i in live], np.int64)
        mask = np.zeros((len(live), S + 1), np.float32)
        for r, i in enumerate(live):
            mask[r, own[i]:S] = neg
        lg, nk = run_step(ids, pos, ck[live], past[live][:, :, :, :, :S].copy(), mask)
        for r, i in enumerate(live):
            past[i, :, :, :, own[i]] = nk[r, :, :, :, 0]
            own[i] += 1
            logs[i].append(lg[r])
            toks[i].append(int(np.argmax(lg[r])))
            if toks[i][-1] == eos or own[i] >= n_steps:
                done[i] = True
    return toks, logs
