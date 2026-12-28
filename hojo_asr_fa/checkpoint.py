"""Shared conversion for exported bundles and direct training-checkpoint loads."""

from collections import OrderedDict

import torch


def merge_state(encoder_state: dict, decoder_state: dict) -> OrderedDict:
    """Keep acoustic weights, the optional Clean offset and the inference decoder."""
    merged = OrderedDict()
    for key, tensor in encoder_state.items():
        if key.startswith("llama_model."):
            continue  # unused decoder copy
        if not key.startswith(("speech_encoder.", "bottleneck.", "ln_speech.")):
            raise KeyError(f"Unexpected encoder key: {key}")
        merged[key] = tensor
    for key, tensor in decoder_state.items():
        if key == "clean_bot_delta":
            if tensor.ndim != 1 or tensor.dtype != torch.float32:
                raise ValueError("clean_bot_delta must be a 1-D FP32 tensor")
            merged[key] = tensor
        elif key.startswith("llama_model."):
            merged["decoder_model." + key.removeprefix("llama_model.")] = tensor.bfloat16()
        else:
            raise KeyError(f"Unexpected decoder key: {key}")
    if "clean_bot_delta" in merged:
        width = merged["decoder_model.model.embed_tokens.weight"].shape[1]
        if merged["clean_bot_delta"].shape != (width,):
            raise ValueError(f"clean_bot_delta must have shape ({width},)")
    return merged
