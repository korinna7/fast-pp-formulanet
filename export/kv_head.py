"""KV-cache static head: the one-graph `kv` part (plus-S / plus-L default, plus-M fallback); the `crosskv` export builds on it.

Self-attn K/V are packed as [B, n_layers, 2, n_heads, past_len, head_dim].
Cross-attn is recomputed from encoder_outputs every step (avoids a traced
If on cache-vs-compute that paddle2onnx would bake to one branch).
"""
from __future__ import annotations

import paddle
import paddle.nn as nn


def patch_ignore_cross_cache():
    import ppocr.modeling.heads.rec_unimernet_head as u

    orig = u.MBartAttention.forward

    def wrapped(
        self,
        hidden_states,
        key_value_states=None,
        past_key_value=None,
        attention_mask=None,
        layer_head_mask=None,
        output_attentions=False,
    ):
        hidden_states = hidden_states.cast("float32")
        if key_value_states is not None:
            past_key_value = None
            key_value_states = key_value_states.cast("float32")
        if past_key_value is not None:
            past_key_value = tuple(p.cast("float32") for p in past_key_value)
        if attention_mask is not None:
            attention_mask = attention_mask.cast("float32")
        return orig(
            self,
            hidden_states,
            key_value_states=key_value_states,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )

    u.MBartAttention.forward = wrapped
    return orig


class KvStaticHead(nn.Layer):
    def __init__(self, single_step_head):
        super().__init__()
        paddle.set_default_dtype("float32")
        cfg = single_step_head.config_decoder
        self.n_layers = int(cfg.decoder_layers)
        self.n_heads = int(cfg.decoder_attention_heads)
        self.d_model = int(cfg.d_model)
        self.head_dim = self.d_model // self.n_heads
        self.encoder_hidden_size = single_step_head.encoder_hidden_size
        self.decoder = single_step_head.decoder
        # Match FahNos no-KV export: is_export mask path. T=1 KV does not
        # need a causal mask (query attends to all past + self).
        inner = getattr(self.decoder, "model", None)
        inner = getattr(inner, "decoder", self.decoder)
        inner.is_export = True
        if hasattr(single_step_head, "enc_to_dec_proj"):
            self.enc_to_dec_proj = single_step_head.enc_to_dec_proj
        self.eval()

    def _unpack(self, past_kv):
        past = []
        for i in range(self.n_layers):
            past.append((past_kv[:, i, 0], past_kv[:, i, 1]))
        return tuple(past)

    def _pack(self, layer_caches):
        layers = []
        for cache in layer_caches:
            layers.append(paddle.stack([cache[0], cache[1]], axis=1))
        return paddle.stack(layers, axis=1)

    def forward(self, decoder_input_ids, encoder_outputs, past_kv):
        decoder_input_ids = decoder_input_ids.cast("int64")
        encoder_hidden = encoder_outputs.cast("float32")
        if hasattr(self, "enc_to_dec_proj"):
            encoder_hidden = self.enc_to_dec_proj(encoder_hidden).cast("float32")
        attn = paddle.ones_like(decoder_input_ids).cast("int64")
        out = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=attn,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=None,
            inputs_embeds=None,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=True,
            past_key_values=self._unpack(past_kv),
            return_dict=True,
        )
        logits = out.logits[:, -1, :].cast("float32")
        present = self._pack(out.past_key_values).cast("float32")
        return logits, present


class KvParallelStaticHead(KvStaticHead):
    """plus-S: last `parallel_step` logits, cache grows by that many tokens."""

    def __init__(self, original_head, parallel_step=3):
        super().__init__(original_head)
        self.parallel_step = parallel_step

    def forward(self, decoder_input_ids, encoder_outputs, past_kv):
        decoder_input_ids = decoder_input_ids.cast("int64")
        encoder_hidden = encoder_outputs.cast("float32")
        if hasattr(self, "enc_to_dec_proj"):
            encoder_hidden = self.enc_to_dec_proj(encoder_hidden).cast("float32")
        attn = paddle.ones_like(decoder_input_ids).cast("int64")
        out = self.decoder(
            input_ids=decoder_input_ids,
            attention_mask=attn,
            encoder_hidden_states=encoder_hidden,
            encoder_attention_mask=None,
            inputs_embeds=None,
            output_attentions=False,
            output_hidden_states=False,
            use_cache=True,
            past_key_values=self._unpack(past_kv),
            return_dict=True,
        )
        logits = out.logits[:, -self.parallel_step :, :].cast("float32")
        present = self._pack(out.past_key_values).cast("float32")
        return logits, present


def empty_past(head, batch=1, past_len=0):
    return paddle.zeros(
        [batch, head.n_layers, 2, head.n_heads, past_len, head.head_dim],
        dtype="float32",
    )


def paddle2onnx_convert(static_dir, onnx_path, p2o_bin) -> bool:
    import subprocess

    cmd = [
        str(p2o_bin),
        "--model_dir",
        str(static_dir.parent),
        "--model_filename",
        static_dir.name + ".json",
        "--params_filename",
        static_dir.name + ".pdiparams",
        "--save_file",
        str(onnx_path),
        "--opset_version",
        "18",
        "--enable_onnx_checker",
        "True",
    ]
    print("paddle2onnx", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("stdout", (r.stdout or "")[-4000:], flush=True)
        print("stderr", (r.stderr or "")[-4000:], flush=True)
        return False
    print("onnx", onnx_path, flush=True)
    return True
