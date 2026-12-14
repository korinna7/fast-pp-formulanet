"""plus-S parallel-step (3-token) attention mask patches and no-KV static head."""
from __future__ import annotations

import paddle
import paddle.nn as nn


def _min_val(dtype):
    return paddle.to_tensor(paddle.finfo(dtype).min, dtype=dtype)


def expand_mask_safe(mask, dtype, tgt_len=None):
    bsz, src_len = mask.shape
    tgt_len = tgt_len if tgt_len is not None else src_len
    expanded = mask[:, None, None, :].expand([bsz, 1, tgt_len, src_len]).cast(dtype)
    inverted = 1.0 - expanded
    return paddle.where(inverted.cast(paddle.bool), _min_val(dtype), inverted)


def make_causal_mask_parallel_safe(
    input_ids_shape, dtype, past_key_values_length=0, parallel_step=3
):
    # Block-causal: token i may attend to j iff j // step <= i // step.
    # Avoid arange(step=)+repeat_interleave: paddle2onnx maps those to Tile
    # with a baked length, which breaks when the host loop grows seq past 3.
    bsz, tgt_len = input_ids_shape
    zero = paddle.to_tensor(0.0, dtype=dtype)
    idx = paddle.arange(tgt_len)
    allow = (idx.reshape([1, -1]) // parallel_step) <= (
        idx.reshape([-1, 1]) // parallel_step
    )
    mask = paddle.where(
        allow,
        zero,
        paddle.full((tgt_len, tgt_len), paddle.finfo(dtype).min, dtype=dtype),
    )
    if past_key_values_length > 0:
        mask = paddle.concat(
            [paddle.zeros([tgt_len, past_key_values_length], dtype=dtype), mask],
            axis=-1,
        )
    return mask[None, None, :, :].expand(
        [bsz, 1, tgt_len, tgt_len + past_key_values_length]
    )


def to_4d_export_parallel(
    self,
    attention_mask_2d,
    query_length,
    dtype,
    key_value_length,
    use_parallel=False,
    parallel_step=3,
    is_export=False,
):
    input_shape = (attention_mask_2d.shape[0], query_length)
    expanded = expand_mask_safe(attention_mask_2d, dtype, tgt_len=input_shape[-1])
    if use_parallel:
        past = key_value_length - query_length
        causal = make_causal_mask_parallel_safe(
            input_shape, dtype, past, parallel_step=parallel_step
        )
        return paddle.where(expanded.cast(paddle.bool), _min_val(dtype), causal)
    return expanded


def to_4d_export_parallel_kv(
    self,
    attention_mask_2d,
    query_length,
    dtype,
    key_value_length,
    use_parallel=False,
    parallel_step=3,
    is_export=False,
):
    past = key_value_length - query_length
    if past > 0 and attention_mask_2d.shape[-1] == query_length:
        ones = paddle.ones(
            [attention_mask_2d.shape[0], past], dtype=attention_mask_2d.dtype
        )
        attention_mask_2d = paddle.concat([ones, attention_mask_2d], axis=-1)
    input_shape = (attention_mask_2d.shape[0], query_length)
    expanded = expand_mask_safe(attention_mask_2d, dtype, tgt_len=query_length)
    if use_parallel:
        causal = make_causal_mask_parallel_safe(
            input_shape, dtype, past, parallel_step=parallel_step
        )
        return paddle.where(expanded.cast(paddle.bool), _min_val(dtype), causal)
    return expanded


def patch_s_masks(kv: bool = False):
    import ppocr.modeling.heads.rec_ppformulanet_head as s_head

    s_head.AttentionMaskConverter.to_4d_export = (
        to_4d_export_parallel_kv if kv else to_4d_export_parallel
    )
    s_head.AttentionMaskConverter._expand_mask = staticmethod(
        lambda mask, dtype, tgt_len=None: expand_mask_safe(mask, dtype, tgt_len)
    )
    s_head.AttentionMaskConverter._expand_mask_export = staticmethod(
        lambda mask, dtype, tgt_len=None: expand_mask_safe(mask, dtype, tgt_len)
    )


class ParallelStaticHead(nn.Layer):
    def __init__(self, original_head, parallel_step=3):
        super().__init__()
        self.encoder_hidden_size = original_head.encoder_hidden_size
        self.parallel_step = parallel_step
        if hasattr(original_head, "enc_to_dec_proj"):
            self.enc_to_dec_proj = original_head.enc_to_dec_proj
        self.decoder = original_head.decoder
        self.eval()

    def forward(self, decoder_input_ids, encoder_outputs):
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
            past_key_values=None,
            return_dict=True,
        )
        return out.logits[:, -self.parallel_step :, :].cast("float32")
