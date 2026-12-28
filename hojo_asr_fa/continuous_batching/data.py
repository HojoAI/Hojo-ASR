"""音频列表读取与特征提取：多线程读 wav、算 Whisper 特征，后台线程按批预取。"""

from __future__ import annotations

import io
import json
import logging
import os
import queue
import threading
import time
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import soundfile
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from hojo_asr_fa.dataset import check_mode

SAMPLE_RATE = 16000
MAX_AUDIO_FRAMES = 10000  # 帧移 10 ms；与 dist_env / test_greenbox filter max_length 一致


AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg", ".opus", ".m4a")


def _strip_audio_ext(name: str) -> str:
    """只去掉音频扩展名：key 里可能本来就带点（如时间戳）。"""
    while name.lower().endswith(AUDIO_EXTS):
        name = os.path.splitext(name)[0]
    return name


@dataclass
class Record:
    index: int
    key: str
    wav: str | bytes  # file path, or encoded audio bytes
    transcript_mode: int = 0

    def __post_init__(self):
        self.transcript_mode = check_mode(self.transcript_mode)


def _audio_source(wav: str | bytes):
    return io.BytesIO(wav) if isinstance(wav, (bytes, bytearray)) else wav


def load_audio_list(path: str) -> list[Record]:
    """每行是 wav 路径、``key<TAB>wav`` 或带 ``wav``（可选 ``key``）的 JSON。"""
    records: list[Record] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            mode = 0
            if line.startswith("{"):
                item = json.loads(line)
                mode = item.get("transcript_mode", 0)
                wav = item.get("wav")
                if not isinstance(wav, str) or not wav:
                    raise ValueError(f"{path}:{line_number} has no wav path")
                key = _strip_audio_ext(str(item.get("key") or os.path.basename(wav)))
            elif "\t" in line:
                key, wav = (part.strip() for part in line.split("\t", 1))
            else:
                wav = line
                key = _strip_audio_ext(os.path.basename(wav))
            records.append(Record(len(records), str(key), wav, mode))
    return records


def sort_by_duration(records: list[Record], num_workers: int = 16) -> list[Record]:
    """从长到短。连续批处理里长句先进槽位，最后剩下的都是短句，收尾等待更少。"""
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, num_workers)) as pool:
        durations = list(pool.map(lambda r: soundfile.info(_audio_source(r.wav)).duration, records))
    order = sorted(range(len(records)), key=lambda i: -durations[i])
    logging.info(
        "sorted %d utterances by duration (%.1f..%.1f s) in %.0f ms",
        len(records),
        durations[order[-1]] if order else 0.0,
        durations[order[0]] if order else 0.0,
        (time.perf_counter() - start) * 1000.0,
    )
    return [records[i] for i in order]


def _features(wav: str | bytes, feat_extractor) -> tuple[np.ndarray | None, float]:
    """返回 ``([帧, mel], 时长)``；超长返回 ``(None, 时长)``。``wav`` 可以是路径或音频字节。"""
    if isinstance(wav, (bytes, bytearray)):
        wav_bytes = bytes(wav)
    else:
        with open(wav, "rb") as handle:
            wav_bytes = handle.read()
    with io.BytesIO(wav_bytes) as buf:
        waveform, sr = torchaudio.load(buf)
    waveform = waveform[0:1, :]
    duration = waveform.size(1) / float(sr)
    if duration * 100 > MAX_AUDIO_FRAMES:
        return None, duration
    if sr != SAMPLE_RATE:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(waveform)
    feats = feat_extractor(
        waveform.squeeze(0).numpy(),
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding=False,
        truncation=False,
    ).input_features
    return np.ascontiguousarray(feats[0].T), duration


_worker_extractor = None


def _init_worker(feat_extractor) -> None:
    global _worker_extractor
    torch.set_num_threads(1)
    _worker_extractor = feat_extractor
    # 第一次 torchaudio.load / 提特征要初始化约 1 s，趁主进程加载模型时做掉
    buf = io.BytesIO()
    soundfile.write(buf, np.zeros(SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, format="WAV")
    buf.seek(0)
    waveform, _ = torchaudio.load(buf)
    feat_extractor(
        waveform[0].numpy(),
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding=False,
        truncation=False,
    )


def _features_in_worker(wav: str | bytes) -> tuple[np.ndarray | None, float]:
    return _features(wav, _worker_extractor)


class FeaturePool:
    """在子进程里提特征。子进程有自己的 GIL，不会和主线程抢着发 CUDA kernel。

    必须在 CUDA 初始化之前创建：用 fork 直接继承已 import 的模块，几乎不花时间；
    spawn 要让每个子进程从头 import torch/transformers，16 个进程要等几十秒。
    """

    def __init__(self, feat_extractor, num_workers: int):
        if torch.cuda.is_initialized():
            raise RuntimeError("FeaturePool 要在 CUDA 初始化前创建（fork 后的子进程不能带 CUDA 上下文）")
        self.num_workers = max(1, int(num_workers))
        self.pool = multiprocessing.get_context("fork").Pool(
            self.num_workers, initializer=_init_worker, initargs=(feat_extractor,)
        )

    def map(self, wavs: list[str | bytes]) -> list[tuple[np.ndarray | None, float]]:
        chunk = max(1, len(wavs) // (self.num_workers * 2))
        return self.pool.map(_features_in_worker, wavs, chunksize=chunk)

    def close(self) -> None:
        self.pool.terminate()
        self.pool.join()


def _extract(record: Record, feat_extractor) -> dict | None:
    return _to_sample(record, *_features(record.wav, feat_extractor))


def _to_sample(record: Record, feat: np.ndarray | None, duration: float) -> dict | None:
    if feat is None:
        logging.warning("skip %s: %.1f s exceeds %d frames", record.key, duration, MAX_AUDIO_FRAMES)
        return None
    return {"record": record, "feat": torch.from_numpy(feat), "duration": duration}


def _collate(samples: list[dict]) -> dict:
    """按帧数从长到短排好再补齐，和原来的 ``padding_for_batch`` 一致。"""
    samples = sorted(samples, key=lambda s: -s["feat"].size(0))
    lengths = torch.tensor([s["feat"].size(0) for s in samples], dtype=torch.long)
    spectrogram = pad_sequence([s["feat"] for s in samples], batch_first=True, padding_value=0)
    if torch.cuda.is_available():
        spectrogram = spectrogram.pin_memory()
        lengths = lengths.pin_memory()
    return {
        "records": [s["record"] for s in samples],
        "spectrogram": spectrogram,
        "lengths": lengths,
        "audio_seconds": float(sum(s["duration"] for s in samples)),
    }


class FeatureLoader:
    """按 ``batch_size`` 切批并行提特征，后台最多攒 ``prefetch_batches`` 批。

    给了 ``process_pool`` 就在子进程里提，否则用 ``num_workers`` 个线程。
    被跳过的语音（超长）放在 ``batch["skipped"]`` 里交给调用方。
    """

    def __init__(
        self,
        records: list[Record],
        feat_extractor,
        batch_size: int,
        num_workers: int = 8,
        prefetch_batches: int = 2,
        process_pool: FeaturePool | None = None,
    ):
        if batch_size < 1 or prefetch_batches < 1:
            raise ValueError("batch_size 与 prefetch_batches 至少为 1")
        self.records = records
        self.feat_extractor = feat_extractor
        self.batch_size = int(batch_size)
        self.num_workers = max(1, int(num_workers))
        self.prefetch_batches = int(prefetch_batches)
        self.process_pool = process_pool

    def __len__(self) -> int:
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[dict]:
        done = object()
        stop = threading.Event()
        pending: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        errors: list[BaseException] = []

        def produce() -> None:
            try:
                with ThreadPoolExecutor(max_workers=self.num_workers) as threads:
                    for start in range(0, len(self.records), self.batch_size):
                        if stop.is_set():
                            return
                        chunk = self.records[start : start + self.batch_size]
                        if self.process_pool is not None:
                            features = self.process_pool.map([r.wav for r in chunk])
                            samples = [_to_sample(r, *f) for r, f in zip(chunk, features)]
                        else:
                            samples = list(threads.map(lambda r: _extract(r, self.feat_extractor), chunk))
                        kept = [s for s in samples if s is not None]
                        skipped = [r for r, s in zip(chunk, samples) if s is None]
                        batch = _collate(kept) if kept else {"records": [], "audio_seconds": 0.0}
                        batch["skipped"] = skipped
                        while not stop.is_set():
                            try:
                                pending.put(batch, timeout=0.5)
                                break
                            except queue.Full:
                                continue
            except BaseException as exc:  # noqa: BLE001 - 交给消费方抛出
                errors.append(exc)
            finally:
                pending.put(done)

        thread = threading.Thread(target=produce, name="feature-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                item = pending.get()
                if item is done:
                    break
                yield item
        finally:
            stop.set()
            while thread.is_alive():
                try:
                    pending.get_nowait()
                except queue.Empty:
                    thread.join(timeout=0.1)
        if errors:
            raise errors[0]
