#
# Copyright 2026 HojoAI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""HOJO ASR model: audio encoder, Conformer adapter, and causal LM decoding."""

from __future__ import annotations

import json
import os
import argparse
import contextlib
import logging
import time
from omegaconf import OmegaConf
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList
from transformers import WhisperFeatureExtractor
from hojo_asr_fa.checkpoint import merge_state
from hojo_asr_fa.wenet.transformer.encoder import ConformerEncoder

from hojo_asr_fa.qwen3_omni_audioencoder import (
    ModifyQwen3OmniMoeAudioEncoder,
    _get_feat_extract_output_lengths,
)
from hojo_asr_fa.dataset import InferenceItems, inference_items, padding_for_batch
from hojo_asr_fa.utils import prepare_sample
from hojo_asr_fa.hf_hub_loader import load_model as load_model_assets
from hojo_asr_fa.hf_hub_loader import resolve_bundle_subpath



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True
)

# This message comes from Transformers, not a log call in this package.
logging.getLogger("transformers.modeling_rope_utils").addFilter(
    lambda record: not record.getMessage().startswith(
        "Unrecognized keys in `rope_scaling` for 'rope_type'='default':"
    )
)

ADAPTER_LEN_BUCKET = 32
# Continuous batching engine used by run_infer: utterances decoded at once, KV cache
# positions per beam (prompt + output; longer utterances fall back to HF generate),
# decode steps between checks for finished slots, and feature-extraction threads.
ENGINE_NUM_SLOTS = 64
ENGINE_MAX_CACHE_LEN = 1024
ENGINE_CHECK_INTERVAL = 4
FEATURE_WORKERS = 16


def _clean_text(text: str) -> str:
    return text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()


def resolve_device(device: int) -> torch.device:
    """Same convention as open_asr_leaderboard ``run_eval.py``: GPU index, or ``<0`` for CPU."""
    if not isinstance(device, int) or isinstance(device, bool):
        raise TypeError(
            f"device must be int (GPU index, or <0 for CPU), like run_eval.py; got {type(device).__name__}: {device!r}"
        )
    if device < 0:
        return torch.device("cpu")
    return torch.device(f"cuda:{device}")

class StopOnTokenSequences(StoppingCriteria):
    """Stop generation when the suffix matches any of the given token sequences."""

    def __init__(self, stop_token_seqs: Optional[List[torch.Tensor]] = None) -> None:
        super().__init__()
        self.stop_token_seqs = stop_token_seqs or []

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any
    ) -> bool:
        for seq in self.stop_token_seqs:
            tail = input_ids[0, -seq.numel() :]
            if seq.numel() > 0 and torch.all(tail == seq).item():
                return True
        return False

class Config:
    def __init__(self, cfg_path):
        self.config = {}
        config = OmegaConf.load(cfg_path)
        self.config = config

    def _convert_to_dot_list(self, opts):
        if opts is None:
            opts = []

        if len(opts) == 0:
            return opts

        has_equal = opts[0].find("=") != -1
        if has_equal:
            return opts

        return [(opt + "=" + value) for opt, value in zip(opts[0::2], opts[1::2])]

    def _convert_node_to_json(self, node):
        container = OmegaConf.to_container(node, resolve=True)
        return json.dumps(container, indent=4, sort_keys=True)

    def to_dict(self):
        return OmegaConf.to_container(self.config)


class HOJO_ASR(nn.Module):
    """End-to-end ASR: encode speech, concat with LLM token embeddings, then `generate` text."""

    # Pad adapter time to a multiple of this many frames; 0 disables bucketing.
    adapter_len_bucket = ADAPTER_LEN_BUCKET
    # False: time encoder/adapter with CUDA events instead of synchronizing the
    # device; read them with ``encode_events_ms`` after a later sync.
    sync_timing = True

    @property
    def device(self) -> torch.device:
        """Device of the first parameter; used to decide whether to enable CUDA autocast."""
        return next(self.parameters()).device

    def autocast_context(self, dtype: torch.dtype = torch.float16):
        """Use autocast on GPU; no-op context on CPU."""
        if self.device.type != "cpu":
            return torch.amp.autocast("cuda", dtype=dtype)
        return contextlib.nullcontext()

    def _tic(self) -> float:
        """Sync the device, then return a start timestamp for elapsed timing."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _toc_ms(self, start: float) -> float:
        """Elapsed milliseconds since ``start``, after the device has finished."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return (time.perf_counter() - start) * 1000.0

    def _mark(self):
        """Timing point: a recorded CUDA event if ``sync_timing`` is off, else a synced clock."""
        if self.sync_timing or self.device.type != "cuda":
            return self._tic()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(self.device))
        return event

    @staticmethod
    def encode_events_ms(events) -> Dict[str, float]:
        """Resolve ``_last_encode_events``; the events must have completed."""
        start, mid, end = events
        return {"speech_encoder": start.elapsed_time(mid), "adapter": mid.elapsed_time(end)}

    def __init__(
        self,
        base_folder: str,
        config: Dict[str, Any]
    ) -> None:
        super().__init__()
        self.base_folder = base_folder
        self.config = config

        llama_path = resolve_bundle_subpath(self.base_folder, self.config.model.get("llama_path", ""))
        encoder_path = os.path.join(self.base_folder, self.config.model.get("encoder_path", ""))
        whisper_model_path = os.path.join(self.base_folder, self.config.model.get("whisper_path", ""))

        # logging.info("llama_path: {}".format(llama_path))
        # logging.info("encoder_path: {}".format(encoder_path))
        # logging.info("whisper_model_path: {}".format(whisper_model_path))


        # logging.info("llama_path: {}".format(llama_path))
        # logging.info("encoder_path: {}".format(encoder_path))
        # logging.info("whisper_model_path: {}".format(whisper_model_path))


        # Match dist_env/infer_llm_multi preprocessing. Long clips are preserved
        # by passing truncation=False at feature-extraction call sites.
        self.feat_extractor = WhisperFeatureExtractor.from_pretrained(whisper_model_path)

        linear_units = self.config.model.get("linear_units", 1280)
        num_blocks = self.config.model.get("num_blocks", 2)
        input_layer = self.config.model.get("input_layer", "embed")
        cnn_module_norm = self.config.model.get("cnn_module_norm", "layer_norm")
        # logging.info("cnn_module_norm: {}".format(cnn_module_norm))
        # print("cnn_module_norm: {}".format(cnn_module_norm))

        num_param = 0
        # logging.info('Loading LLaMA Tokenizer llama_path: {}'.format(llama_path))
        self.tokenizer = AutoTokenizer.from_pretrained(llama_path)
        self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        # Training checkpoints include <BOT>/<EOA>, so the embedding rows are 151672.
        self.tokenizer.add_special_tokens(
            {'additional_special_tokens': ['<BOT>', '<EOA>']},
            replace_additional_special_tokens=False,
        )
        self.tokenizer.padding_side = "right"
        self.bot_token_id = self.tokenizer.convert_tokens_to_ids('<BOT>')
        self.eoa_token_id = self.tokenizer.convert_tokens_to_ids('<EOA>')
        self.bos_token_id = self.tokenizer.bos_token_id


        # logging.info('Loading LLaMA Model (config only, weights from safetensors)')
        llama_config = AutoConfig.from_pretrained(llama_path)
        self.decoder_model = AutoModelForCausalLM.from_config(
            llama_config, dtype=torch.bfloat16
        )

        if any('qwen' in arch.lower() for arch in self.decoder_model.config.architectures):
            qwen_special_token = "<|im_start|>"
            self.bos_token_id = self.tokenizer.get_vocab()[qwen_special_token]
        
        llm_num_param = sum([p.numel() for p in self.decoder_model.parameters()])
        num_param += llm_num_param
        # logging.info("llm_num_param: {:.3f} M".format(llm_num_param / 1024 /1024))
        self.decoder_model.resize_token_embeddings(len(self.tokenizer))
        self.register_buffer("clean_bot_delta", None)
        if self.config.model.get("transcript_mode_enabled", False):
            self.clean_bot_delta = torch.zeros(llama_config.hidden_size, dtype=torch.float32)
        
        # Same windows as the official Qwen3 Omni encoder + FA2 (outputs match
        # bit for bit), but calls flash_attn_varlen_func directly.
        # logging.info('Loading Encoder')
        omni_config = AutoConfig.from_pretrained(encoder_path)
        audio_config = omni_config.thinker_config.audio_config
        audio_config.n_window = 1500
        audio_config.n_window_infer = 3000
        self.speech_encoder = ModifyQwen3OmniMoeAudioEncoder(audio_config)
        encoder_output_size = omni_config.thinker_config.audio_config.output_dim
        
        speech_num_param = sum([p.numel() for p in self.speech_encoder.parameters()])
        num_param += speech_num_param
        # logging.info("speech_num_param: {:.3f} M".format(speech_num_param / 1024 /1024))
        assert cnn_module_norm == "layer_norm", "cnn_module_norm must be layer_norm"
        self.bottleneck = ConformerEncoder(
            encoder_output_size,
            self.decoder_model.config.hidden_size, 
            linear_units=linear_units, 
            num_blocks=num_blocks, 
            input_layer=input_layer,
            cnn_module_norm=cnn_module_norm,
        )

        self.ln_speech = nn.LayerNorm(self.decoder_model.config.hidden_size)
        bottleneck_num_param = sum([p.numel() for p in self.bottleneck.parameters()])
        num_param += bottleneck_num_param
        # logging.info("bottleneck_num_param: {:.3f} M".format(bottleneck_num_param / 1024 /1024))

        # ContinuousBeamEngine reused across run_infer calls.
        self._continuous_engine = None
        self._frontend_warmed: set = set()

    def build_padding_mask(self, lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
        """Build a 2D boolean mask where True marks padded positions.

        Args:
            lengths: Per-sequence valid lengths, shape (B,).
            max_len: Time-axis cap; 0 means use the max length in the batch.

        Returns:
            Boolean tensor of shape (B, T); True means that timestep is padding.
        """
        batch_size = lengths.size(0)
        max_len = max_len if max_len > 0 else int(lengths.max().item())
        time_idx = torch.arange(max_len, dtype=torch.int64, device=lengths.device)
        time_grid = time_idx.unsqueeze(0).expand(batch_size, max_len)
        len_grid = lengths.unsqueeze(-1)
        return time_grid >= len_grid

    def encode_speech(
        self,
        spectrogram: torch.Tensor,
        spectrogram_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mel features -> audio encoder -> Conformer bottleneck.

        This intentionally mirrors dist_env and SALMONN_LLM_FT.encode_speech.
        """
        with self.autocast_context():
            max_len = spectrogram.size(1)
            valid_mask = ~self.build_padding_mask(spectrogram_lengths, max_len).to(
                spectrogram.device
            )
            packed_input = spectrogram[valid_mask].transpose(0, 1)
            t_enc = self._mark()
            enc_states = self.speech_encoder(packed_input, spectrogram_lengths)
            hidden = enc_states.last_hidden_state
            emb_lens = _get_feat_extract_output_lengths(spectrogram_lengths, 3000)
            segments = hidden.split(emb_lens.tolist(), dim=0)
            speech_embeddings = torch.nn.utils.rnn.pad_sequence(
                segments, batch_first=True, padding_value=0.0
            )
            max_T = speech_embeddings.size(1)
            enc_pad_mask = ~self.build_padding_mask(emb_lens, max_T).to(emb_lens.device)
            length_for_adapter = enc_pad_mask.sum(dim=1).to(speech_embeddings.device)
            t_adp = self._mark()

            # cuDNN (torch 2.9) builds a new conv plan (~250 ms) for every unseen
            # length, so pad time to a few fixed buckets. Mask per utterance inside Conformer.
            step = int(self.adapter_len_bucket or 0)
            bucket = -(-max_T // step) * step if step > 0 else max_T
            if bucket > max_T:
                speech_embeddings = F.pad(speech_embeddings, (0, 0, 0, bucket - max_T))
            speech_embeddings, attn = self.bottleneck(speech_embeddings, length_for_adapter)
            speech_embeddings = self.ln_speech(speech_embeddings[:, :max_T])
            attn = attn[:, :, :max_T].squeeze(1)
            t_end = self._mark()

        if isinstance(t_enc, torch.cuda.Event):
            self._last_encode_events = (t_enc, t_adp, t_end)
            self._last_encode_ms = None
        else:
            self._last_encode_ms = {
                "speech_encoder": (t_adp - t_enc) * 1000.0,
                "adapter": (t_end - t_adp) * 1000.0,
            }
        return speech_embeddings, attn

    def infer(
        self,
        batch: Dict[str, Any],
        generation_config: Dict[str, Any],
    ) -> List[str]:
        """Decode one batch (already moved to device by `prepare_sample`); returns a list of strings."""
        spectrogram = batch["spectrogram"]
        spectrogram_lengths = batch["spectrogram_lens"]
        batch_size = spectrogram.shape[0]

        speech_embeddings, speech_attn = self.encode_speech(
            spectrogram,
            spectrogram_lengths,
        )

        bos_column = speech_attn[:, :1]
        bos_ids = (
            torch.ones(batch_size, 1, dtype=torch.int32, device=speech_embeddings.device)
            * self.bos_token_id
        )
        bos_embeds = self.decoder_model.model.embed_tokens(bos_ids)

        bot_ids =(
            torch.ones(batch_size, 1, dtype=torch.int32, device=speech_embeddings.device)
            * self.bot_token_id
        )
        bot_embeds = self.decoder_model.model.embed_tokens(bot_ids)
        mode = batch.get("transcript_mode")
        if mode is not None:
            if self.clean_bot_delta is None:
                if mode.any():
                    raise ValueError("Clean mode requires a dual-mode Decoder")
            else:
                delta = mode.reshape(batch_size, 1, 1).float() * self.clean_bot_delta
                bot_embeds = bot_embeds + delta.to(bot_embeds.dtype)

        inputs_embeds = torch.cat([bos_embeds, speech_embeddings,bot_embeds], dim=1)
        attention_mask = torch.cat([bos_column, speech_attn, bos_column], dim=1)

        stop_tensor = torch.tensor([-100], device=self.device)
        criteria = StoppingCriteriaList(
            [StopOnTokenSequences(stop_token_seqs=[stop_tensor])]
        )

        max_tokens = generation_config.get("max_new_tokens", 200)
        feat_len = speech_embeddings.size(1)
        max_new_tokens = min(max_tokens, int(feat_len * 2) + 10) 
        max_new_tokens = max(max_new_tokens, 10)


        # max_new_tokens = generation_config.get("max_new_tokens", 200)

        eos_token_id = self.tokenizer.eos_token_id

        t_dec = self._tic()
        output_ids = self.decoder_model.generate(
            inputs_embeds=inputs_embeds,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            #max_new_tokens=generation_config.get("max_new_tokens", 200),
            stopping_criteria=criteria,
            num_beams=generation_config.get("num_beams", 4),
            do_sample=generation_config.get("do_sample", False),
            min_length=generation_config.get("min_length", 1),
            temperature=generation_config.get("temperature", 1.0),
            top_p=generation_config.get("top_p", 0.9),
            repetition_penalty=generation_config.get("repetition_penalty", 1.0),
            length_penalty=generation_config.get("length_penalty", 1.0),
            attention_mask=attention_mask,
        )
        dec_ms = self._toc_ms(t_dec)
        self.last_infer_timings_ms = {
            "speech_encoder": self._last_encode_ms["speech_encoder"],
            "adapter": self._last_encode_ms["adapter"],
            "decoder": dec_ms,
        }
        return self.tokenizer.batch_decode(output_ids, add_special_tokens=False)

    def continuous_engine(self):
        """Return the warmed-up ``ContinuousBeamEngine`` over ``decoder_model``, built once.

        Slots and cache length are fixed by ``ENGINE_NUM_SLOTS`` / ``ENGINE_MAX_CACHE_LEN``;
        beam search settings come from the model's ``generate`` config. The KV cache
        (``slots * num_beams * cache_len`` positions) stays allocated for reuse.
        """
        if self._continuous_engine is not None:
            return self._continuous_engine
        from hojo_asr_fa.continuous_batching import ContinuousBeamEngine

        generation_config = self.config.generate
        # Prefer decoder generation_config (same source HF generate uses when eos is omitted).
        # After HOJO load this is typically a single id (151645); forcing [im_end, endoftext]
        # was A/B'd on urgent2024 and did not close the WJ gap (9.93% vs 9.90%).
        eos_token_id = self.decoder_model.generation_config.eos_token_id
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        settings = {
            "num_slots": ENGINE_NUM_SLOTS,
            "num_beams": int(generation_config.get("num_beams", 1)),
            "max_cache_len": ENGINE_MAX_CACHE_LEN,
            "max_new_tokens": max(int(generation_config.get("max_new_tokens", 200)), 1),
            "eos_token_id": eos_token_id,
            "repetition_penalty": float(generation_config.get("repetition_penalty", 1.0)),
            "length_penalty": float(generation_config.get("length_penalty", 1.0)),
        }
        # logging.info("building continuous batching engine: %s", settings)
        engine = ContinuousBeamEngine(self.decoder_model, **settings)
        engine.warmup()
        self._continuous_engine = engine
        return engine

    def warmup_frontend(self, batch_size: int) -> None:
        """Build encoder / adapter kernels for ``batch_size`` once per batch size."""
        from hojo_asr_fa.continuous_batching import warmup_frontend

        warm_key = (batch_size, self.adapter_len_bucket)
        if warm_key not in self._frontend_warmed:
            warmup_frontend(self, batch_size, self.adapter_len_bucket)
            self._frontend_warmed.add(warm_key)

    def run_infer(
        self,
        audio_input: Union[str, Sequence[str], Sequence[bytes], Sequence[np.ndarray]],
        *,
        seed: int = 777,
        batch_size: int = 1,
        cuda_enabled: bool = True,
        transcript_mode: int | list[int] | tuple[int, ...] | None = None,
    ) -> List[Dict[str, str]]:
        """Transcribe ``audio_input``; returns ``[{"key": ..., "text": ...}]`` in input order.

        ``audio_input`` is one wav path, an scp file (``id<TAB>path`` lines or jsonl), or
        a list of wav paths, encoded audio bytes, or 16 kHz numpy arrays.

        transcript_mode: 0 for ordinary, 1 for Clean, or one value per utterance.
        Omit to use each JSONL row's transcript_mode (defaults to 0).

        On CUDA without sampling this runs the continuous batching engine: ``batch_size``
        utterances go through the encoder and adapter together, while up to
        ``ENGINE_NUM_SLOTS`` utterances decode at once. The engine and its KV cache stay
        allocated for later calls. Utterances too long for the engine are decoded with
        HF ``generate``.

        ``cuda_enabled=False``, a CPU model, or ``do_sample`` in the generate config use
        HF ``generate`` in micro-batches of ``batch_size``; ``seed`` only matters there.
        """
        items, source_kind = inference_items(audio_input, transcript_mode)
        if not items:
            return []
        if self.clean_bot_delta is None and any(mode for _, _, mode in items):
            raise ValueError("Clean mode requires a dual-mode Decoder")
        # Events, graph capture, warmup and fallback must share the model's device.
        context = torch.cuda.device(self.device) if self.device.type == "cuda" else contextlib.nullcontext()
        with context:
            return self._transcribe(items, source_kind, seed, max(1, int(batch_size)), cuda_enabled)

    def _transcribe(self, items, source_kind, seed, batch_size, cuda_enabled):
        use_engine = (
            cuda_enabled
            and self.device.type == "cuda"
            and not bool(self.config.generate.get("do_sample", False))
        )
        if not use_engine:
            return self._run_infer_generate(
                items, seed=seed, batch_size=batch_size
            )

        from hojo_asr_fa.continuous_batching import Record, log_timing, transcribe

        records = [Record(index, key, wav, mode) for index, (key, wav, mode) in enumerate(items)]
        logging.info("Dataset input type is %s, continuous batching", source_kind)
        engine = self.continuous_engine()
        self.warmup_frontend(batch_size)

        self.eval()
        tokens, stats = transcribe(
            self,
            engine,
            records,
            encoder_batch=batch_size,
            check_interval=ENGINE_CHECK_INTERVAL,
            num_workers=FEATURE_WORKERS,
        )
        # log_timing(stats)
        order = sorted(tokens)
        texts = self.tokenizer.batch_decode([tokens[i] for i in order], skip_special_tokens=False)
        by_index = dict(zip(order, texts))
        results = [
            {"key": record.key, "text": _clean_text(by_index.get(record.index, ""))}
            for record in records
        ]

        encoder_ms, adapter_ms = stats["encoder_ms"], stats["adapter_ms"]
        totals_ms = {
            "speech_encoder": encoder_ms,
            "adapter": adapter_ms,
            # Decoding overlaps encoding; this is the rest of the wall time.
            "decoder": max(stats["wall_s"] * 1000.0 - encoder_ms - adapter_ms, 0.0),
        }
        audio_seconds = stats["audio_s"]
        if stats["skipped"]:
            logging.info(
                "%d utterances too long for the engine, decoding them with HF generate",
                len(stats["skipped"]),
            )
            for index in stats["skipped"]:
                fallback = self._run_infer_generate([items[index]], seed=seed, batch_size=1)
                if fallback:
                    results[index]["text"] = fallback[0]["text"]
                for name in totals_ms:
                    totals_ms[name] += self.last_infer_timings_ms[name]
                audio_seconds += self.last_audio_seconds
        self._record_infer_timing(totals_ms, audio_seconds)
        return results

    def _record_infer_timing(self, totals_ms: Dict[str, float], audio_seconds: float) -> None:
        self.last_infer_timings_ms = totals_ms
        self.last_audio_seconds = audio_seconds
        total_ms = sum(totals_ms.values())
        self.last_infer_rtf = {
            name: (ms / 1000.0) / audio_seconds if audio_seconds > 0 else float("inf")
            for name, ms in totals_ms.items()
        }
        self.last_infer_rtf["total"] = (
            (total_ms / 1000.0) / audio_seconds if audio_seconds > 0 else float("inf")
        )
        # logging.info(
            # "infer timing speech_encoder=%.2f ms rtf=%.4f adapter=%.2f ms rtf=%.4f "
            # "decoder=%.2f ms rtf=%.4f total=%.2f ms rtf=%.4f audio=%.3f s",
            # totals_ms["speech_encoder"],
            # self.last_infer_rtf["speech_encoder"],
            # totals_ms["adapter"],
            # self.last_infer_rtf["adapter"],
            # totals_ms["decoder"],
            # self.last_infer_rtf["decoder"],
            # total_ms,
            # self.last_infer_rtf["total"],
            # audio_seconds,
        # )

    def _run_infer_generate(self, items, *, seed: int, batch_size: int) -> List[Dict[str, str]]:
        """Decode resolved (key, wav, mode) items in micro-batches, restoring input order."""
        generation_config = self.config.generate
        datapipe = InferenceItems(items, self.feat_extractor).batch(
            batch_size, wrapper_class=padding_for_batch, drop_last=False
        )
        total = len(items)
        num_batches = (total + batch_size - 1) // batch_size
        logging.info(
            "HF inference, %d utterances, %d batches (batch size %d)",
            total,
            num_batches,
            batch_size,
        )

        rng = torch.Generator()
        rng.manual_seed(seed)
        loader = DataLoader(datapipe, batch_size=None, generator=rng)

        total_res: List[Dict[str, str]] = []
        totals_ms = {"speech_encoder": 0.0, "adapter": 0.0, "decoder": 0.0}
        audio_seconds = 0.0
        self.eval()
        with torch.no_grad():
            for batch_index, batch in enumerate(loader, start=1):
                audio_seconds += float(batch.get("audio_seconds", 0.0))
                batch_data = prepare_sample(
                    batch, cuda_enabled=self.device.type == "cuda", device=self.device
                )
                n = batch_data["spectrogram"].shape[0]
                # logging.info("Decoding batch size: %s", n)

                keys = batch_data["id"]
                original_index = batch_data.get("original_index", list(range(n)))
                with self.autocast_context():
                    texts = self.infer(batch_data, generation_config)
                batch_ms = self.last_infer_timings_ms
                for name in totals_ms:
                    totals_ms[name] += batch_ms[name]

                batch_results: List[Optional[Dict[str, str]]] = [None] * n
                for j in range(n):
                    key = keys[j] if isinstance(keys[j], str) else str(keys[j])
                    orig = original_index[j]
                    batch_results[orig] = {"key": key, "text": _clean_text(texts[j])}
                total_res.extend(batch_results)
                batch_audio = float(batch.get("audio_seconds", 0.0))
                batch_ms_total = sum(batch_ms.values())
                rtf = batch_ms_total / 1000.0 / batch_audio if batch_audio else 0.0
                logging.info(
                    "batch %d/%d done: %d/%d utterances, "
                    "encoder %.0f ms, adapter %.0f ms, decoder %.0f ms, rtf %.4f",
                    batch_index,
                    num_batches,
                    len(total_res),
                    total,
                    batch_ms["speech_encoder"],
                    batch_ms["adapter"],
                    batch_ms["decoder"],
                    rtf,
                )
        self._record_infer_timing(totals_ms, audio_seconds)
        return total_res

    @classmethod
    def load_model(
        cls,
        folder_path: str,
        device: int = 0,
        *,
        cache_dir: Optional[str] = None,
        revision: Optional[str] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
    ) -> HOJO_ASR:
        """Load weights from safetensors, and set eval mode.

        Args:
            folder_path: Local model directory or Hugging Face repo id.
            device: GPU index, or ``<0`` for CPU (same as open_asr_leaderboard ``run_eval.py``).
            cache_dir: Optional Hub cache directory (repo id only).
            revision: Optional Hub revision (repo id only).
            token: Optional Hugging Face API token (repo id only).
            local_files_only: Use only cached Hub files when downloading.
        """
        assets = load_model_assets(
            folder_path,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
        )
        logging.info(
            "Loading weights from %s (source=%s)",
            assets.safetensors_path,
            assets.source,
        )
        cfg = Config(assets.config_path)

        model = cls(base_folder=assets.base_folder, config=cfg.config)

        state = load_file(assets.safetensors_path)
        model._load_inference_state(state)
        del state
        model._finish_load(device)
        return model

    def load_training_checkpoints(
        self,
        encoder_ckpt: str,
        decoder_ckpt: str,
        device: int = 0,
    ) -> None:
        """Load an encoder+adapter ``.pth`` and a decoder ``.pth``, then move to ``device``.

        Encoder checkpoints store ``speech_encoder`` / ``bottleneck`` / ``ln_speech``.
        Decoder checkpoints store ``llama_model.*``, renamed here to ``decoder_model.*``.
        ``device`` is a GPU index, or ``<0`` for CPU (same as ``run_eval.py``).
        """
        logging.info("Load encoder+adapter checkpoint: %s", encoder_ckpt)
        encoder_obj = torch.load(encoder_ckpt, map_location="cpu")
        if not isinstance(encoder_obj, dict) or "model" not in encoder_obj:
            raise KeyError(f"Encoder checkpoint has no 'model' key: {encoder_ckpt}")

        logging.info("Load decoder checkpoint: %s", decoder_ckpt)
        decoder_obj = torch.load(decoder_ckpt, map_location="cpu")
        if not isinstance(decoder_obj, dict) or "model" not in decoder_obj:
            raise KeyError(f"Decoder checkpoint has no 'model' key: {decoder_ckpt}")

        state = merge_state(encoder_obj["model"], decoder_obj["model"])
        del encoder_obj, decoder_obj
        self._load_inference_state(state)
        del state
        self._finish_load(device)
        logging.info("Training checkpoints loaded on %s", resolve_device(device))

    def _load_inference_state(self, state: dict) -> None:
        delta = state.get("clean_bot_delta")
        if delta is not None:
            width = self.decoder_model.config.hidden_size
            if delta.dtype != torch.float32 or delta.shape != (width,):
                raise ValueError(f"Expected FP32 clean_bot_delta of shape ({width},)")
            self.clean_bot_delta = torch.empty_like(delta)
        elif self.config.model.get("transcript_mode_enabled", False):
            raise ValueError("Dual-mode model is missing clean_bot_delta")
        else:
            self.clean_bot_delta = None
        self.load_state_dict(state, strict=True, assign=True)
        # assign=True retains checkpoint dtypes even for a BF16 decoder constructor.
        self.decoder_model.bfloat16()
        self._continuous_engine = None

    def _share_decoder_embeddings(self) -> None:
        """Restore weight sharing lost by assign=True, only for identical weights."""
        decoder = self.decoder_model
        if not getattr(decoder.config, "tie_word_embeddings", False):
            return
        input_embeddings = decoder.get_input_embeddings()
        output_embeddings = decoder.get_output_embeddings()
        if input_embeddings is None or output_embeddings is None:
            return
        input_weight = input_embeddings.weight
        output_weight = output_embeddings.weight
        if input_weight is output_weight:
            return
        if (
            input_weight.shape != output_weight.shape
            or input_weight.dtype != output_weight.dtype
            or input_weight.device != output_weight.device
            or input_weight.is_meta
            or output_weight.is_meta
            or not torch.equal(input_weight, output_weight)
        ):
            logging.warning("Decoder embedding weights differ; keeping them independent.")
            return
        output_embeddings.weight = input_weight
        logging.info("Shared identical decoder input and output embedding weights.")

    def _finish_load(self, device: int) -> None:
        """Common tail of every weight loader: rebuild RoPE buffers, move to device, eval."""
        self._revive_meta_buffers()
        self._share_decoder_embeddings()
        torch_device = resolve_device(device)
        self.to(torch_device)
        for module in self.modules():
            if module.__class__.__name__ == "Qwen3RotaryEmbedding":
                module.original_inv_freq = module.inv_freq
        self.eval()

    def compile_decoder(self, dynamic=False) -> None:
        """Compile the decoder forward pass.

        ``dynamic=True`` keeps one graph across different batch sizes and audio
        lengths. Padding still follows the longest utterance in the batch; only
        the compiled shape stays shared. ``generate`` itself is left alone
        because its Python loop and stopping check break the graph.
        """
        if getattr(self, "_decoder_compiled", False):
            return
        self.decoder_model.forward = torch.compile(
            self.decoder_model.forward,
            dynamic=dynamic,
            fullgraph=False,
        )
        self._decoder_compiled = True
        logging.info("Compiled decoder forward with torch.compile (dynamic=%s)", dynamic)

    def _revive_meta_buffers(self) -> None:
        """RoPE inv_freq is not stored in the checkpoint and stays on the meta device."""
        for module in self.modules():
            if module.__class__.__name__ != "Qwen3RotaryEmbedding":
                continue
            inv_freq, module.attention_scaling = module.rope_init_fn(module.config, device="cpu")
            module.register_buffer("inv_freq", inv_freq, persistent=False)
            module.original_inv_freq = module.inv_freq

        meta_names = [
            name
            for name, tensor in list(self.named_parameters()) + list(self.named_buffers())
            if tensor is not None and tensor.is_meta
        ]
        if meta_names:
            raise RuntimeError(
                "Meta tensors remain after checkpoint load: " + ", ".join(meta_names[:20])
            )
