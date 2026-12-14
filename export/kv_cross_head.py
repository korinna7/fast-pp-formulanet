"""plus-M head split in two graphs: cross K/V once per crop + a masked single-step decoder.

The older single-graph head (`kv_head.py`, the head_kv fallback) recomputes the cross-attention K/V (enc_to_dec_proj and
the k_proj/v_proj of every layer, ~0.6 GMAC) from `encoder_outputs` at every decode step.
Here that part is its own graph, run once per crop:

  CrossKvNet   encoder_outputs [B,N,2048]            -> cross_kv [B,L,2,H,N,D]
  StepNet      decoder_input_ids [B,1] i64,
               position_ids      [B,1] i64,   (index of the input token in its own row)
               cross_kv          [B,L,2,H,N,D],
               past_kv           [B,L,2,H,S,D],  (rows may be shorter than S)
               self_mask         [B,S+1] f32     (additive: 0 = visible, -1e9 = hidden;
                                                  the last column is the new token, 0)
                                                  -> logits [B,V], new_kv [B,L,2,H,1,D]

StepNet returns only the new token's K/V (the host writes it into its own cache), and
attends to the past and to the new token separately, so nothing is concatenated or copied
inside the graph. With one row, position = past length and an all-zero mask it computes
exactly what KvStaticHead computes; rows of different lengths share one padded `past_kv`
through `position_ids` and `self_mask`.

The layers are the loaded MBart decoder modules; only the data flow is rewritten, so the
split is exact up to float summation order.
"""
from __future__ import annotations

import paddle
import paddle.nn as nn
import paddle.nn.functional as F


class _Parts:
    """Shared access to the decoder pieces of a PPFormulaNet single-step head."""

    def __init__(self, single_step_head):
        cfg = single_step_head.config_decoder
        self.n_layers = int(cfg.decoder_layers)
        self.n_heads = int(cfg.decoder_attention_heads)
        self.d_model = int(cfg.d_model)
        self.head_dim = self.d_model // self.n_heads
        self.encoder_hidden_size = single_step_head.encoder_hidden_size
        self.lm = single_step_head.decoder  # CustomMBartForCausalLM
        self.dec = self.lm.model.decoder  # CustomMBartDecoder


class CrossKvNet(nn.Layer):
    def __init__(self, single_step_head):
        super().__init__()
        p = _Parts(single_step_head)
        self.n_layers, self.n_heads, self.head_dim = p.n_layers, p.n_heads, p.head_dim
        self.d_model = p.d_model
        self.encoder_hidden_size = p.encoder_hidden_size
        self.enc_to_dec_proj = single_step_head.enc_to_dec_proj
        self.layers = p.dec.layers
        self.eval()

    def forward(self, encoder_outputs):
        h = self.enc_to_dec_proj(encoder_outputs.cast("float32"))  # [B,N,d]
        per_layer = []
        for layer in self.layers:
            att = layer.encoder_attn
            k = att.k_proj(h).reshape([0, -1, self.n_heads, self.head_dim]).transpose([0, 2, 1, 3])
            v = att.v_proj(h).reshape([0, -1, self.n_heads, self.head_dim]).transpose([0, 2, 1, 3])
            per_layer.append(paddle.stack([k, v], axis=1))  # [B,2,H,N,D]
        return paddle.stack(per_layer, axis=1)  # [B,L,2,H,N,D]


class StepNet(nn.Layer):
    def __init__(self, single_step_head):
        super().__init__()
        p = _Parts(single_step_head)
        self.n_layers, self.n_heads, self.head_dim = p.n_layers, p.n_heads, p.head_dim
        self.d_model = p.d_model
        self.dec = p.dec
        self.lm_head = p.lm.lm_head
        self.embed_scale = float(p.dec.embed_scale)
        self.pos_offset = int(p.dec.embed_positions.offset)
        self.eval()

    def _heads(self, x):  # [B,1,d] -> [B,H,1,D]
        return x.reshape([0, 1, self.n_heads, self.head_dim]).transpose([0, 2, 1, 3])

    def forward(self, decoder_input_ids, position_ids, cross_kv, past_kv, self_mask):
        dec = self.dec
        ids = decoder_input_ids.cast("int64")
        pos = position_ids.cast("int64") + self.pos_offset
        h = dec.embed_tokens(ids) * self.embed_scale
        h = h + F.embedding(pos, dec.embed_positions.weight)
        h = dec.layernorm_embedding(h)
        mask = self_mask.cast("float32").unsqueeze(1).unsqueeze(1)  # [B,1,1,S+1]
        new_kv = []
        for i, layer in enumerate(dec.layers):
            # self-attention over (past rows + the new token)
            res = h
            x = layer.self_attn_layer_norm(h)
            att = layer.self_attn
            q = self._heads(att.q_proj(x) * att.scaling)
            k = self._heads(att.k_proj(x))
            v = self._heads(att.v_proj(x))
            s_past = paddle.matmul(q, past_kv[:, i, 0], transpose_y=True)  # [B,H,1,S]
            s_new = (q * k).sum(axis=-1, keepdim=True)  # [B,H,1,1]
            w = F.softmax(paddle.concat([s_past, s_new], axis=-1) + mask, axis=-1)
            o = paddle.matmul(w[:, :, :, :-1], past_kv[:, i, 1]) + w[:, :, :, -1:] * v
            o = o.transpose([0, 2, 1, 3]).reshape([0, 1, self.d_model])
            h = res + att.out_proj(o)
            new_kv.append(paddle.stack([k, v], axis=1))  # [B,2,H,1,D]
            # cross-attention over the precomputed encoder K/V
            res = h
            x = layer.encoder_attn_layer_norm(h)
            att = layer.encoder_attn
            q = self._heads(att.q_proj(x) * att.scaling)
            w = F.softmax(paddle.matmul(q, cross_kv[:, i, 0], transpose_y=True), axis=-1)
            o = paddle.matmul(w, cross_kv[:, i, 1])
            o = o.transpose([0, 2, 1, 3]).reshape([0, 1, self.d_model])
            h = res + att.out_proj(o)
            # feed-forward
            res = h
            x = layer.final_layer_norm(h)
            h = res + layer.fc2(layer.activation_fn(layer.fc1(x)))
        h = dec.layer_norm(h)
        logits = self.lm_head(h)[:, 0, :].cast("float32")  # [B,V]
        return logits, paddle.stack(new_kv, axis=1).cast("float32")  # [B,L,2,H,1,D]
