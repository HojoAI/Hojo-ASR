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

"""Inference datapipes: wav path lists or scp (utterance_id<TAB>path)."""

import io
import json
import os
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import IterDataPipe
from transformers import WhisperFeatureExtractor


def padding_for_batch(samples: List[dict]) -> dict:
    """Sort a micro-batch by frame length (descending), pad feats, for `prepare_sample`.

    Args:
        samples: List of dicts with ``key`` and ``feat``; ``feat`` has shape (T, F).

    Returns:
        Batch dict with ``id``, ``spectrogram``, ``spectrogram_lens``, and
        ``original_index`` (position ``j`` in the sorted batch maps to input
        sample ``original_index[j]``).
    """
    assert isinstance(samples, list)
    feat_lengths = torch.tensor(
        [x["feat"].size(0) for x in samples], dtype=torch.int32
    )
    order = torch.argsort(feat_lengths, descending=True)
    lengths = torch.tensor(
        [samples[i]["feat"].size(0) for i in order], dtype=torch.int64
    )
    feats_sorted = [samples[i]["feat"] for i in order]
    keys_sorted = [samples[i]["key"] for i in order]
    audio_seconds = float(sum(samples[i].get("duration", 0.0) for i in order))
    original_index = order.tolist()
    padded = pad_sequence(feats_sorted, batch_first=True, padding_value=0)
    return {
        "id": keys_sorted,
        "transcript_mode": torch.tensor([samples[i].get("transcript_mode", 0) for i in order]),
        "spectrogram": padded,
        "spectrogram_lens": lengths,
        "original_index": original_index,
        "audio_seconds": audio_seconds,
    }


def _load_wav_path_to_sample(
    wav_path: str,
    utterance_id: str,
    feat_extractor: WhisperFeatureExtractor,
    sample_rate: int,
    max_audio_len: int,
    min_audio_len: int,
) -> Optional[dict]:
    """Load one wav, extract Whisper features; drop if length not in [min, max] (frame scale)."""
    with open(wav_path, "rb") as f:
        wav_bytes = f.read()
    with io.BytesIO(wav_bytes) as buf:
        waveform, sr = torchaudio.load(buf)
    if waveform.size(0) != 1:
        waveform = waveform[0:1, :]
    duration = waveform.size(1) / float(sr)
    num_frames = duration * 100
    if num_frames < min_audio_len or num_frames > max_audio_len:
        return None
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=sample_rate
        )(waveform)
        sr = sample_rate
    waveform = waveform.squeeze(0)
    feats = feat_extractor(
        waveform.numpy(),
        sampling_rate=sr,
        return_tensors="pt",
        padding=False,
        truncation=False,
    ).input_features
    feat = feats.squeeze(0).transpose(0, 1)
    # Do not keep raw wav bytes here: prefetch keeps several batches in flight.
    return {
        "key": utterance_id,
        "feat": feat,
        "duration": duration,
    }


def _load_wav_bytes_to_sample(
    wav_bytes: bytes,
    utterance_id: str,
    feat_extractor: WhisperFeatureExtractor,
    sample_rate: int,
    max_audio_len: int,
    min_audio_len: int,
) -> Optional[dict]:
    """Load audio FROM BYTES, extract Whisper features; drop if length not in [min, max]."""
    with io.BytesIO(wav_bytes) as buf:
        waveform, sr = torchaudio.load(buf)

    if waveform.size(0) != 1:
        waveform = waveform[0:1, :]
    duration = waveform.size(1) / float(sr)
    # num_frames = duration * 100
    # if num_frames < min_audio_len or num_frames > max_audio_len:
    #     return None

    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=sample_rate
        )(waveform)

    waveform = waveform.squeeze(0)
    feats = feat_extractor(
        waveform.numpy(),
        sampling_rate=sample_rate,
        return_tensors="pt",
        padding=False,
        truncation=False,
    ).input_features
    feat = feats.squeeze(0).transpose(0, 1)
    return {
        "key": utterance_id,
        "feat": feat,
        "duration": duration,
    }


def _first_meaningful_scp_line(scp_path: str) -> Optional[str]:
    """Return the first non-empty, non-comment line in an scp file; None if empty."""
    with open(scp_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                return s
    return None


def _is_tab_separated_id_path(line: str) -> bool:
    """True if the line looks like ``utterance_id<TAB>wav_path``."""
    if "\t" not in line:
        return False
    utt_id, path = line.split("\t", 1)
    return bool(utt_id.strip()) and bool(path.strip())


# Treat these extensions as audio files; do not sniff them as scp by first line alone.
_AUDIO_EXTENSIONS_EXCLUDED_FROM_SCP_SNIFF = (
    ".wav"
)


def is_scp_input(path: str) -> bool:
    """Recognize SCP/JSONL files and tab-separated lists without a standard suffix."""
    if not isinstance(path, str) or not os.path.isfile(path):
        return False
    lower = path.lower()
    if lower.endswith((".scp", ".jsonl")):
        return True
    if lower.endswith(_AUDIO_EXTENSIONS_EXCLUDED_FROM_SCP_SNIFF):
        return False
    first = _first_meaningful_scp_line(path)
    return first is not None and _is_tab_separated_id_path(first)


def resolve_infer_audio_input(
    audio_input: Union[str, List[str]],
) -> Tuple[Union[str, List[str]], str]:
    """Resolve inference input: returns (wav path(s) or single scp path, ``'wav'`` | ``'scp'``)."""
    if isinstance(audio_input, str):
        if is_scp_input(audio_input):
            return audio_input, "scp"
        return audio_input, "wav"
    if isinstance(audio_input, (list, tuple)):
        if len(audio_input) > 0 and isinstance(audio_input[0], bytes):
            return audio_input, "bytes" 
        elif len(audio_input) > 0 and isinstance(audio_input[0], np.ndarray):
            return list(audio_input), "numpy"
        return list(audio_input), "wav"
    raise TypeError(
        "audio_input must be str (single wav or scp) or a list of wav paths"
    )


class WavListDatasetSource(IterDataPipe):
    """Iterate wav file paths in order; ``key`` is the basename without extension."""

    def __init__(
        self,
        audio_paths: Union[str, List[str]],
        feat_extractor: WhisperFeatureExtractor,
        sample_rate: int = 16000,
        max_audio_len: int = 30000,
        min_audio_len: int = 0,
    ) -> None:
        super().__init__()
        self.feat_extractor = feat_extractor
        self.audio_paths = (
            [audio_paths] if isinstance(audio_paths, str) else list(audio_paths)
        )
        self.sample_rate = sample_rate
        self.max_audio_len = max_audio_len
        self.min_audio_len = min_audio_len

    def __iter__(self):
        for path in self.audio_paths:
            utt_id = os.path.splitext(os.path.basename(path))[0]
            sample = _load_wav_path_to_sample(
                path,
                utt_id,
                self.feat_extractor,
                self.sample_rate,
                self.max_audio_len,
                self.min_audio_len,
            )
            if sample is not None:
                yield sample

    #def __len__(self) -> int:
    #    return len(self.audio_paths)


class ScpListDatasetSource(IterDataPipe):
    """Scp file: each line ``wav_id<TAB>wav_path`` or a jsonl row; ``key`` is wav_id."""

    def __init__(
        self,
        scp_path: str,
        feat_extractor: WhisperFeatureExtractor,
        sample_rate: int = 16000,
        max_audio_len: int = 30000,
        min_audio_len: int = 0,
    ) -> None:
        super().__init__()
        self.feat_extractor = feat_extractor
        self.sample_rate = sample_rate
        self.max_audio_len = max_audio_len
        self.min_audio_len = min_audio_len
        self.records = _parse_scp_rows(scp_path)

    def __iter__(self):
        for utt_id, wav_path, mode in self.records:
            sample = _load_wav_path_to_sample(
                wav_path,
                utt_id,
                self.feat_extractor,
                self.sample_rate,
                self.max_audio_len,
                self.min_audio_len,
            )
            if sample is not None:
                sample["transcript_mode"] = mode
                yield sample


class AudioBytesDatasetSource(IterDataPipe):
    """Input: LIST OF AUDIO BYTES. No files needed."""
    def __init__(
        self,
        audio_bytes_list: List[bytes],
        feat_extractor: WhisperFeatureExtractor,
        sample_rate: int = 16000,
        max_audio_len: int = 30000,
        min_audio_len: int = 0,
    ) -> None:
        super().__init__()
        self.feat_extractor = feat_extractor
        self.bytes_list = audio_bytes_list
        self.sample_rate = sample_rate
        self.max_audio_len = max_audio_len
        self.min_audio_len = min_audio_len

    def __iter__(self):
        for idx, wav_bytes in enumerate(self.bytes_list):
            utt_id = f"sample_{idx}"
            sample = _load_wav_bytes_to_sample(
                wav_bytes,
                utt_id,
                self.feat_extractor,
                self.sample_rate,
                self.max_audio_len,
                self.min_audio_len,
            )
            #if sample is not None:
            yield sample

def numpy_list_to_bytes_list(numpy_list: list[np.ndarray], sr: int = 16000) -> list[bytes]:
    bytes_list = []
    for audio_np in numpy_list:
        buf = io.BytesIO()
        sf.write(buf, audio_np, sr, format='WAV', subtype='PCM_16')
        audio_bytes = buf.getvalue()
        bytes_list.append(audio_bytes)
        buf.close()
    return bytes_list


def check_mode(value: int) -> int:
    if not isinstance(value, int) or value not in (0, 1):
        raise ValueError(f"transcript_mode must be 0 (ordinary) or 1 (Clean), got {value!r}")
    return int(value)


def _parse_scp_rows(scp_path: str) -> List[Tuple[str, str, int]]:
    records = []
    with open(scp_path, "r", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith("{"):
                row = json.loads(line)
                mode = check_mode(row.get("transcript_mode", 0))
                utt_id, wav_path = str(row["key"]), str(row.get("wav") or row["path"])
            elif not line or line.startswith("#") or "\t" not in line:
                continue
            else:
                mode = 0
                utt_id, wav_path = line.split("\t", 1)
            utt_id, wav_path = utt_id.strip(), wav_path.strip()
            if utt_id and wav_path:
                records.append((utt_id, wav_path, mode))
    return records


def audio_input_to_path_records(
    audio_input: Union[str, List[str]],
) -> Tuple[List[Tuple[str, str]], str]:
    """Resolve wav/scp input into ``[(utt_id, wav_path), ...]`` plus source kind."""
    paths_or_scp, kind = resolve_infer_audio_input(audio_input)
    if kind == "scp":
        return [(k, w) for k, w, _ in _parse_scp_rows(paths_or_scp)], kind
    if kind != "wav":
        raise TypeError(f"path records only support wav/scp input, got {kind}")
    paths = [paths_or_scp] if isinstance(paths_or_scp, str) else list(paths_or_scp)
    records = [
        (os.path.splitext(os.path.basename(path))[0], path) for path in paths
    ]
    return records, kind


def audio_input_to_items(
    audio_input: Union[str, List[str], List[bytes], List[np.ndarray]],
) -> Tuple[List[Tuple[str, Union[str, bytes]]], str]:
    """Resolve any inference input into ``[(utt_id, wav path or audio bytes), ...]`` plus kind.

    Keys match the DataPipe sources: wav basename, scp id, or ``sample_{idx}``.
    """
    data, kind = resolve_infer_audio_input(audio_input)
    if kind == "numpy":
        data = numpy_list_to_bytes_list(data, sr=16000)
    if kind in ("bytes", "numpy"):
        return [(f"sample_{idx}", wav_bytes) for idx, wav_bytes in enumerate(data)], kind
    return audio_input_to_path_records(audio_input)


def inference_items(audio_input, transcript_mode=None):
    """Resolve modes once, before filtering, batching or sorting. Explicit modes override JSONL."""
    if isinstance(audio_input, str) and is_scp_input(audio_input):
        rows, kind = _parse_scp_rows(audio_input), "scp"
    else:
        items, kind = audio_input_to_items(audio_input)
        rows = [(key, wav, 0) for key, wav in items]
    if transcript_mode is None:
        return rows, kind
    if isinstance(transcript_mode, int):
        modes = [check_mode(transcript_mode)] * len(rows)
    else:
        if not isinstance(transcript_mode, (list, tuple)) or len(transcript_mode) != len(rows):
            raise ValueError("Pass a single transcript_mode or one mode per utterance")
        modes = [check_mode(mode) for mode in transcript_mode]
    return [(key, wav, mode) for (key, wav, _), mode in zip(rows, modes)], kind


def _load_item(item, feat_extractor, sample_rate, max_audio_len, min_audio_len):
    key, wav, mode = item
    load = _load_wav_bytes_to_sample if isinstance(wav, bytes) else _load_wav_path_to_sample
    sample = load(wav, key, feat_extractor, sample_rate, max_audio_len, min_audio_len)
    if sample is not None:
        sample["transcript_mode"] = mode
    return sample


class InferenceItems(IterDataPipe):
    """Decode resolved items for HF, including individual continuous-engine fallbacks."""

    def __init__(self, items, feat_extractor):
        self.items = items
        self.feat_extractor = feat_extractor

    def __iter__(self):
        for item in self.items:
            sample = _load_item(item, self.feat_extractor, 16000, 30000, 0)
            if sample is None:
                raise ValueError(f"Audio outside supported duration range: {item[0]}")
            yield sample


def _load_path_records(
    records: Sequence[Union[Tuple[str, str], Tuple[str, Union[str, bytes], int]]],
    feat_extractor: WhisperFeatureExtractor,
    sample_rate: int,
    max_audio_len: int,
    min_audio_len: int,
    num_workers: int,
) -> List[dict]:
    """Load and extract features for one micro-batch. Threads overlap disk + CPU work."""
    if not records:
        return []
    workers = max(1, int(num_workers))

    def _one(record):
        # Accept older callers' (key, path) pairs as ordinary transcription.
        item = (*record, 0) if len(record) == 2 else record
        return _load_item(item, feat_extractor, sample_rate, max_audio_len, min_audio_len)

    if workers == 1 or len(records) == 1:
        samples = [_one(record) for record in records]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(records))) as pool:
            samples = list(pool.map(_one, records))
    return [sample for sample in samples if sample is not None]


class PrefetchBatchLoader:
    """Build padded batches ahead of the GPU consumer.

    * ``num_workers``: threads used to load/extract utterances inside one batch.
    * ``prefetch_batches``: how many finished batches to keep queued for the GPU.
    """

    def __init__(
        self,
        records: Sequence[Union[Tuple[str, str], Tuple[str, Union[str, bytes], int]]],
        feat_extractor: WhisperFeatureExtractor,
        batch_size: int,
        num_workers: int = 8,
        prefetch_batches: int = 2,
        sample_rate: int = 16000,
        max_audio_len: int = 30000,
        min_audio_len: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if prefetch_batches < 1:
            raise ValueError("prefetch_batches must be >= 1")
        self.records = list(records)
        self.feat_extractor = feat_extractor
        self.batch_size = int(batch_size)
        self.num_workers = max(1, int(num_workers))
        self.prefetch_batches = int(prefetch_batches)
        self.sample_rate = sample_rate
        self.max_audio_len = max_audio_len
        self.min_audio_len = min_audio_len

    def __len__(self) -> int:
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[dict]:
        done = object()
        pending: queue.Queue = queue.Queue(maxsize=self.prefetch_batches)
        error_box: List[BaseException] = []

        def _producer() -> None:
            try:
                for start in range(0, len(self.records), self.batch_size):
                    chunk = self.records[start : start + self.batch_size]
                    samples = _load_path_records(
                        chunk,
                        self.feat_extractor,
                        self.sample_rate,
                        self.max_audio_len,
                        self.min_audio_len,
                        self.num_workers,
                    )
                    if samples:
                        pending.put(padding_for_batch(samples))
            except BaseException as exc:  # noqa: BLE001 - surface to consumer
                error_box.append(exc)
            finally:
                pending.put(done)

        thread = threading.Thread(target=_producer, name="asr-prefetch", daemon=True)
        thread.start()
        try:
            while True:
                item = pending.get()
                if item is done:
                    break
                yield item
        finally:
            thread.join()
        if error_box:
            raise error_box[0]


def infer_prefetch_loader(
    audio_input: Union[str, List[str]],
    feat_extractor: WhisperFeatureExtractor,
    batch_size: int = 1,
    num_workers: int = 8,
    prefetch_batches: int = 2,
) -> Tuple[PrefetchBatchLoader, str]:
    """Preferred inference loader: parallel wav read + Whisper feats, with batch prefetch."""
    records, kind = inference_items(audio_input)
    loader = PrefetchBatchLoader(
        records,
        feat_extractor,
        batch_size=batch_size,
        num_workers=num_workers,
        prefetch_batches=prefetch_batches,
    )
    return loader, kind


def infer_datapipe(
    audio_input: Union[str, List[str], List[np.ndarray]],
    feat_extractor: WhisperFeatureExtractor,
    batch_size: int = 1,
    num_workers: int = 0,
) -> Tuple[IterDataPipe, str]:
    """Pick ``WavListDatasetSource`` or ``ScpListDatasetSource`` from input, then batch.

    Returns (batched pipe, ``'wav'`` | ``'scp'``).

    ``num_workers`` is accepted for API compatibility; use ``infer_prefetch_loader``
    for threaded load + prefetch.
    """
    del num_workers
    paths_or_scp, kind = resolve_infer_audio_input(audio_input)
    if kind == "scp":
        src = ScpListDatasetSource(paths_or_scp, feat_extractor)
    elif kind == "bytes":
        src = AudioBytesDatasetSource(paths_or_scp, feat_extractor)
    elif kind == "numpy":
        bytes_list = numpy_list_to_bytes_list(paths_or_scp, sr=16000)
        src = AudioBytesDatasetSource(bytes_list, feat_extractor)
    else:
        src = WavListDatasetSource(paths_or_scp, feat_extractor)

    wrapper = partial(padding_for_batch)
    return src.batch(batch_size, wrapper_class=wrapper, drop_last=False), kind
