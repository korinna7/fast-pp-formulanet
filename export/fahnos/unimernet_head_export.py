# Vendored from https://github.com/FahNos/pp_formula_to_onnx (Apache-2.0), commit 2b02514, path
# ppocr/modeling/heads/rec_unimernet_head.py (a modified copy of PaddlePaddle/PaddleOCR,
# Copyright (c) 2025 PaddlePaddle Authors, Apache License 2.0, see ../../LICENSE).
# Our changes: FahNos edited that file in place; here only its functional differences from the upstream file
# (PaddleOCR v3.2.0) are kept, as a runtime patch of the upstream classes (docstring removals are not copied);
# comments translated to English.
"""Trace-safe attention masks for the PP-FormulaNet head export.

FahNos changed AttentionMaskConverter (mask dtype follows the model dtype, `paddle.where` instead of
`masked_fill_` when the tensor has none, the new `to_4d_safe_export`) and made MBartAttention.scaling a
numpy float32. `install()` applies the same changes to the upstream module; call it before the model is
built. It is idempotent.
"""
import numpy as np
import paddle


def _make_causal_mask(
    input_ids_shape,
    dtype,
    past_key_values_length=0,
    sliding_window=None,
    is_export=False,
):
    bsz, tgt_len = input_ids_shape

    if is_export:
        mask = paddle.full((tgt_len, tgt_len), paddle.finfo(dtype).min, dtype=dtype)
    else:
        mask = paddle.full((tgt_len, tgt_len), paddle.finfo(dtype).min, dtype=dtype)

    mask_cond = paddle.arange(mask.shape[-1])

    if hasattr(mask, "masked_fill_"):
        mask = mask.masked_fill_(
            mask_cond < (mask_cond + 1).reshape([mask.shape[-1], 1]), 0
        )
    else:
        condition = mask_cond < (mask_cond + 1).reshape([mask.shape[-1], 1])
        mask = paddle.where(condition, paddle.to_tensor(0.0, dtype=dtype), mask)

    return mask[None, None, :, :].expand(
        [bsz, 1, tgt_len, tgt_len + past_key_values_length]
    )


def to_4d_safe_export(
    self,
    attention_mask_2d,
    query_length,
    dtype,
    key_value_length,
):
    input_shape = (attention_mask_2d.shape[0], query_length)

    # expanded mask
    bsz, src_len = attention_mask_2d.shape
    tgt_len = input_shape[-1]

    expanded_mask = (
        attention_mask_2d[:, None, None, :].expand([bsz, 1, tgt_len, src_len]).cast(dtype)
    )
    one_tensor = paddle.to_tensor(1.0, dtype=dtype)
    inverted_mask = one_tensor - expanded_mask

    # masked_fill_ ==> where
    mask_bool = inverted_mask.cast(paddle.bool)
    min_val = paddle.finfo(dtype).min
    final_mask = paddle.where(mask_bool, min_val, inverted_mask)

    if (input_shape[-1] > 1 or self.sliding_window is not None) and self.is_causal:
        if key_value_length is None:
            # default to query_length
            key_value_length = query_length

        past_key_values_length = key_value_length - query_length  # noqa: F841

        causal_mask = paddle.tril(paddle.ones((tgt_len, tgt_len), dtype=dtype))
        causal_mask = paddle.where(
            causal_mask == 0,
            min_val,
            paddle.to_tensor(0.0, dtype=dtype),
        )

        # expand the causal mask
        causal_4d = causal_mask[None, None, :, :].expand([bsz, 1, tgt_len, tgt_len])

        return causal_4d

    return final_mask


def to_4d(
    self,
    attention_mask_2d,
    query_length,
    dtype,
    key_value_length,
    is_export=False,
):
    input_shape = (attention_mask_2d.shape[0], query_length)
    causal_4d_mask = None
    if (input_shape[-1] > 1 or self.sliding_window is not None) and self.is_causal:
        if key_value_length is None:
            raise ValueError(
                "This attention mask converter is causal. Make sure to pass `key_value_length` to correctly create a causal mask."
            )

        past_key_values_length = key_value_length - query_length

        causal_4d_mask = self._make_causal_mask(
            input_shape,
            dtype,
            past_key_values_length=past_key_values_length,
            sliding_window=self.sliding_window,
            is_export=is_export,
        )
    elif self.sliding_window is not None:
        raise NotImplementedError(
            "Sliding window is currently only implemented for causal masking"
        )

    expanded_attn_mask = self._expand_mask(
        attention_mask_2d, dtype, tgt_len=input_shape[-1]
    )

    if causal_4d_mask is not None:
        if is_export:
            expanded_attn_mask = causal_4d_mask
            return expanded_attn_mask
        else:
            if hasattr(expanded_attn_mask, "cast") and hasattr(causal_4d_mask, "masked_fill_"):
                expanded_attn_mask = causal_4d_mask.masked_fill_(
                    expanded_attn_mask.cast(paddle.bool), paddle.finfo(dtype).min
                )
            else:
                # fallback for the static graph
                mask_bool = expanded_attn_mask.cast(paddle.bool)
                min_val = paddle.finfo(dtype).min
                expanded_attn_mask = paddle.where(mask_bool, min_val, causal_4d_mask)

    expanded_4d_mask = expanded_attn_mask

    return expanded_4d_mask


def _expand_mask(self, mask, dtype, tgt_len=None):
    bsz, src_len = mask.shape
    tgt_len = tgt_len if tgt_len is not None else src_len

    expanded_mask = (
        mask[:, None, None, :].expand([bsz, 1, tgt_len, src_len]).cast(dtype)
    )
    one_tensor = paddle.to_tensor(1.0, dtype=dtype)
    inverted_mask = one_tensor - expanded_mask

    if hasattr(inverted_mask, "masked_fill_") and hasattr(inverted_mask, "cast"):
        return inverted_mask.masked_fill_(
            inverted_mask.cast(paddle.bool), paddle.finfo(dtype).min
        )
    else:
        mask_bool = inverted_mask.cast(paddle.bool)
        min_val = paddle.finfo(dtype).min
        return paddle.where(mask_bool, min_val, inverted_mask)


def install() -> None:
    """Patch ppocr.modeling.heads.rec_unimernet_head in place (idempotent)."""
    import ppocr.modeling.heads.rec_unimernet_head as m

    if getattr(m, "_ppf_trace_safe_masks", False):
        return
    conv = m.AttentionMaskConverter
    conv._make_causal_mask = staticmethod(_make_causal_mask)
    conv.to_4d_safe_export = to_4d_safe_export
    conv.to_4d = to_4d
    conv._expand_mask = _expand_mask

    attn_init = m.MBartAttention.__init__

    def init_with_f32_scaling(self, *args, **kwargs):
        attn_init(self, *args, **kwargs)
        self.scaling = np.float32(self.scaling)  # FahNos: np.float32(head_dim**-0.5)

    m.MBartAttention.__init__ = init_with_f32_scaling
    m._ppf_trace_safe_masks = True
