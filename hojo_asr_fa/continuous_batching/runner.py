"""连续批处理调度：音频编码器 + adapter 按批算，解码器按槽位连续调度。

调度循环：
  1. 每隔 ``check_interval`` 步调一次 ``engine.collect``，取回已结束的槽位；
  2. 有空槽位就从待解码队列取 prompt 预填充进去，队列不够时再编码下一批音频；
  3. 所有在跑的槽位一起推进一步（一次 CUDA Graph 重放）。
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Any

import torch

from .data import FeatureLoader, FeaturePool, Record
from .engine import ContinuousBeamEngine


def warmup_frontend(frontend, batch_size: int, adapter_bucket: int) -> None:
    """编码器 conv 的 cuDNN plan、flash-attn kernel、adapter 各长度档的 plan 提前建好。"""
    encoder = frontend.speech_encoder
    device = frontend.device
    start = time.perf_counter()
    frames = min(1000, int(encoder.n_window) * 2)
    lengths = torch.full((batch_size,), frames, device=device, dtype=torch.long)
    packed = torch.zeros(int(encoder.num_mel_bins), batch_size * frames, device=device)
    with torch.no_grad(), frontend.autocast_context():
        encoder(packed, lengths)
        if adapter_bucket > 0:
            dim = encoder.proj2.out_features
            for length in range(adapter_bucket, 384 + 1, adapter_bucket):
                x = torch.zeros(batch_size, length, dim, device=device)
                frontend.bottleneck(x, torch.full((batch_size,), length, device=device))
    torch.cuda.synchronize(device)
    # logging.info("frontend warmup: batch %d, %.0f ms", batch_size, (time.perf_counter() - start) * 1000.0)


class PromptBuilder:
    """编码一批音频，拆成每条语音的 ``[bos, 有效语音帧, bot]`` 嵌入。"""

    def __init__(self, frontend, dtype: torch.dtype):
        self.frontend = frontend
        self.dtype = dtype
        embed = frontend.decoder_model.get_input_embeddings()
        device = frontend.device
        with torch.no_grad():
            ids = torch.tensor([frontend.bos_token_id, frontend.bot_token_id], device=device)
            bos, bot = embed(ids).to(dtype)
        self.bos = bos.unsqueeze(0)
        self.bot = bot.unsqueeze(0)
        delta = frontend.clean_bot_delta
        self.clean_bot = None if delta is None else self.bot + delta.to(dtype)
        self.events: list = []

    def timings_ms(self) -> tuple[float, float]:
        """Total encoder / adapter GPU time; call after the device is synchronized."""
        parts = [self.frontend.encode_events_ms(events) for events in self.events]
        return sum(p["speech_encoder"] for p in parts), sum(p["adapter"] for p in parts)

    @torch.no_grad()
    def __call__(self, batch: dict) -> list[tuple[Any, torch.Tensor]]:
        device = self.frontend.device
        spectrogram = batch["spectrogram"].to(device, non_blocking=True)
        lengths = batch["lengths"].to(device, non_blocking=True)
        speech, attn = self.frontend.encode_speech(spectrogram, lengths)
        self.events.append(self.frontend._last_encode_events)
        valid = (attn != 0).sum(dim=1).tolist()
        prompts = []
        for row, (record, length) in enumerate(zip(batch["records"], valid)):
            body = speech[row, : int(length)].to(self.dtype)
            bot = self.clean_bot if record.transcript_mode else self.bot
            if bot is None:
                raise ValueError("Clean mode requires a dual-mode Decoder")
            prompts.append((record, torch.cat((self.bos, body, bot), dim=0)))
        return prompts


def transcribe(
    frontend,
    engine: ContinuousBeamEngine,
    records: list[Record],
    *,
    encoder_batch: int,
    check_interval: int = 4,
    num_workers: int = 8,
    prefetch_batches: int = 2,
    process_pool: FeaturePool | None = None,
) -> tuple[dict[int, list[int]], dict]:
    """Decode ``records``; returns ``{record.index: token ids}`` and timing stats.

    Utterances that are too long (feature or prompt length) get no tokens and are
    listed in ``stats["skipped"]`` by record index.
    """
    check_interval = max(1, int(check_interval))
    loader = FeatureLoader(
        records,
        frontend.feat_extractor,
        batch_size=encoder_batch,
        num_workers=num_workers,
        prefetch_batches=prefetch_batches,
        process_pool=process_pool,
    )
    previous_sync_timing = frontend.sync_timing
    frontend.sync_timing = False
    try:
        builder = PromptBuilder(frontend, engine.dtype)
        batches = iter(loader)
        pending: deque = deque()
        owner: dict[int, Any] = {}
        tokens: dict[int, list[int]] = {}
        skipped: list[int] = []
        total = len(records)
        num_batches = max(1, (total + encoder_batch - 1) // encoder_batch)
        batch_index = 0
        encoded = 0
        exhausted = False
        steps = 0
        busy_slot_steps = 0
        prefill_calls = 0
        audio_seconds = 0.0
        data_wait = 0.0
        previous_elapsed = 0.0
        start = time.perf_counter()
        logging.info(
            "Dataset %d utterances, %d encoder batches (batch size %d)",
            total,
            num_batches,
            encoder_batch,
        )

        while True:
            free = engine.free_slots()
            while free and len(pending) < len(free) and not exhausted:
                wait_start = time.perf_counter()
                batch = next(batches, None)
                data_wait += time.perf_counter() - wait_start
                if batch is None:
                    exhausted = True
                    break
                for record in batch["skipped"]:
                    tokens[record.index] = []
                    skipped.append(record.index)
                    encoded += 1
                if not batch["records"]:
                    continue
                audio_seconds += batch["audio_seconds"]
                for record, prompt in builder(batch):
                    if prompt.shape[0] > engine.max_prompt_len:
                        logging.warning(
                            "skip %s: prompt %d exceeds max_cache_len %d",
                            record.key,
                            prompt.shape[0],
                            engine.max_cache_len,
                        )
                        tokens[record.index] = []
                        skipped.append(record.index)
                        encoded += 1
                        continue
                    pending.append((record, prompt))
                    encoded += 1
                batch_index += 1
                elapsed = time.perf_counter() - start
                batch_elapsed = elapsed - previous_elapsed
                previous_elapsed = elapsed
                batch_audio = batch["audio_seconds"]
                # Per-batch RTF is this batch's wall time over its own audio.
                # The dataset RTF is the final "timing:" line.
                logging.info(
                    "batch %d/%d done: %d/%d utterances, rtf %.4f",
                    batch_index,
                    num_batches,
                    encoded,
                    total,
                    batch_elapsed / batch_audio if batch_audio else 0.0,
                )

            if free and pending:
                take = [pending.popleft() for _ in range(min(len(free), len(pending)))]
                slots = free[: len(take)]
                engine.prefill(slots, [prompt for _, prompt in take])
                prefill_calls += 1
                for slot, (record, _) in zip(slots, take):
                    owner[slot] = record

            if engine.num_busy() == 0:
                if exhausted and not pending:
                    break
                continue

            busy_slot_steps += engine.num_busy()
            engine.step()
            steps += 1
            if steps % check_interval == 0:
                for slot, ids in engine.collect().items():
                    tokens[owner.pop(slot).index] = ids

        torch.cuda.synchronize(engine.device)
        wall = time.perf_counter() - start
        encoder_ms, adapter_ms = builder.timings_ms()
    finally:
        frontend.sync_timing = previous_sync_timing
    stats = {
        "wall_s": wall,
        "audio_s": audio_seconds,
        "data_wait_s": data_wait,
        "encoder_ms": encoder_ms,
        "adapter_ms": adapter_ms,
        "steps": steps,
        "prefill_calls": prefill_calls,
        "slot_occupancy": busy_slot_steps / (steps * engine.num_slots) if steps else 0.0,
        "skipped": skipped,
    }
    return tokens, stats


def log_timing(stats: dict) -> None:
    audio = stats["audio_s"]
    logging.info(
        "timing: wall %.2f s (data wait %.2f s), encoder %.0f ms, adapter %.0f ms, "
        "steps %d, prefill calls %d, slot occupancy %.1f%%, audio %.1f s, rtf %.4f",
        stats["wall_s"],
        stats["data_wait_s"],
        stats["encoder_ms"],
        stats["adapter_ms"],
        stats["steps"],
        stats["prefill_calls"],
        stats["slot_occupancy"] * 100.0,
        audio,
        stats["wall_s"] / audio if audio else 0.0,
    )
