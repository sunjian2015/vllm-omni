# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-addressed H3 clip latents for continuation across requests.

The video server tags each H3 request with ``extra_args["latent_cache_key"]``
(its job id). A finished request stores its denoised video/audio latents here,
on CPU. A later request naming that key in ``extra_args["continue_from"]``
samples a window whose hidden first frames repeat the cached tail, carried as a
frame-0 timeline guide, so no clip is decoded and re-encoded.
Everything else in that request -- references, timeline guides, latent edits,
driving audio, long-video windows -- addresses the returned frames only; the
encoder maps it past the hidden overlap and the decoder trims the overlap.

Every DiT rank runs the same forward on identical inputs, so each rank stores
an identical copy and nothing is broadcast. The cache is per worker process:
it does not survive a restart and is not shared between data-parallel replicas.
"""

from __future__ import annotations

import os
import re
import threading
import gc
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass

import torch

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.continuation_request import ContinuationRequest
from vllm_omni.model_executor.models.minimax_h3.long_video import MINIMAX_H3_MAX_CONTINUATION_SECONDS

from .continuation_new import LatentPrefix, _audio_t, _video_t

LATENT_CACHE_KEY = "latent_cache_key"
# ``--additional-config`` key for the cache size in clips; 0 disables it.
LATENT_CACHE_CLIPS_CONFIG = "latent_cache_clips"
DEFAULT_LATENT_CACHE_CLIPS = 16
_FPS = 24
_MAX_TIMELINE_FRAMES = int(MINIMAX_H3_MAX_CONTINUATION_SECONDS * _FPS)


@dataclass(frozen=True)
class CachedClip:
    """Denoised latents of one clip, placed on the chain's global frame timeline."""

    video: torch.Tensor  # [1, C, latent_t, latent_h, latent_w]
    audio: torch.Tensor  # [2, C, audio_t]
    start_frame: int
    num_frames: int

    @property
    def end_frame(self) -> int:
        return self.start_frame + self.num_frames


def latent_cache_clips(additional_config: Mapping[str, object] | None) -> int:
    """The cache size from ``--additional-config``, or the default."""
    value = (additional_config or {}).get(LATENT_CACHE_CLIPS_CONFIG, DEFAULT_LATENT_CACHE_CLIPS)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be a non-negative integer, got {value!r}")
    return value


class LatentClipCache:
    """Thread-safe LRU of :class:`CachedClip` keyed by video job id."""

    def __init__(self, capacity: int = DEFAULT_LATENT_CACHE_CLIPS) -> None:
        if capacity < 0:
            raise ValueError(f"{LATENT_CACHE_CLIPS_CONFIG} must be non-negative")
        self.capacity = capacity
        self._clips: OrderedDict[str, CachedClip] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._clips)

    def put(self, key: str, clip: CachedClip) -> None:
        if self.capacity == 0:
            return
        with self._lock:
            self._clips[key] = clip
            self._clips.move_to_end(key)
            while len(self._clips) > self.capacity:
                self._clips.popitem(last=False)

    def get(self, key: str) -> CachedClip | None:
        with self._lock:
            clip = self._clips.get(key)
            if clip is not None:
                self._clips.move_to_end(key)
            return clip

    def clear(self) -> None:
        with self._lock:
            self._clips.clear()


@dataclass(frozen=True)
class LatentContinuation:
    """The hidden prefix of one request and the global AV span it samples."""

    prefix: LatentPrefix
    num_frames: int  # window frames, overlap included

    @property
    def audio_t(self) -> int:
        start = self.prefix.start_frame
        return _audio_t(start + self.num_frames) - _audio_t(start)

    @property
    def overlap_audio_t(self) -> int:
        return int(self.prefix.audio.shape[-1])


def plan_latent_continuation(
    clip: CachedClip,
    request: ContinuationRequest,
    *,
    num_frames: int,
    latent_h: int,
    latent_w: int,
) -> LatentContinuation:
    """Place a ``num_frames`` window so its first ``overlap`` frames repeat the clip tail."""
    overlap = request.overlap_frames
    if tuple(clip.video.shape[-2:]) != (latent_h, latent_w):
        raise OmniClientError(
            "MiniMax H3 continue_from requires the same canvas as the source video: "
            f"source latent {tuple(clip.video.shape[-2:])}, request latent {(latent_h, latent_w)}"
        )
    if overlap > clip.num_frames:
        raise OmniClientError(
            f"MiniMax H3 continue_overlap_frames ({overlap}) exceeds the source video ({clip.num_frames} frames)"
        )
    if overlap >= num_frames:
        raise OmniClientError(
            f"MiniMax H3 continuation window ({num_frames} frames) must exceed continue_overlap_frames ({overlap})"
        )
    start = clip.end_frame - overlap
    if start + num_frames > _MAX_TIMELINE_FRAMES:
        raise OmniClientError(
            f"MiniMax H3 continuation chains are limited to {MINIMAX_H3_MAX_CONTINUATION_SECONDS:g} seconds"
        )
    overlap_audio_t = _audio_t(clip.end_frame) - _audio_t(start)
    if overlap_audio_t > clip.audio.shape[-1]:
        raise OmniClientError("MiniMax H3 cached source audio is shorter than the requested overlap")
    prefix = LatentPrefix(
        video=clip.video[:, :, -_video_t(overlap) :],
        audio=clip.audio[..., -overlap_audio_t:],
        start_frame=start,
        overlap_frames=overlap,
    )
    return LatentContinuation(prefix=prefix, num_frames=num_frames)


def trim_decoded_overlap(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    frames: int,
    audio_fraction: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Drop the hidden overlap from decoded ``[B, C, F, H, W]`` frames and ``[..., S]`` audio."""
    if audio is not None:
        audio = audio[..., round(audio.shape[-1] * audio_fraction) :]
    return video[:, :, frames:], audio


# H3 Motion Context Save/Load Latent. Unlike the in-memory job-id cache,
# these AV pairs survive a worker restart. The caller chooses a trusted
# output/input root; untrusted relative paths can never escape that root.
_SLOT = re.compile(r"_(\d{5}|clip\d{3})\.safetensors$")


def _inside(root: str | os.PathLike[str], value: str) -> str:
    base = os.path.realpath(os.fspath(root))
    candidate = os.path.realpath(os.path.join(base, value))
    if os.path.commonpath((base, candidate)) != base:
        raise OmniClientError("MiniMax H3 latent path must remain inside its configured root")
    return candidate


def save_motion_context_latent(
    root: str | os.PathLike[str],
    filename_prefix: str,
    video: torch.Tensor,
    audio: torch.Tensor,
    *,
    clip_index: int = 0,
) -> str:
    """Atomically save a nested AV sampler output in the ComfyUI v1 format.

    ``clip_index > 0`` overwrites a fixed accepted-clip slot, while zero
    numbers every run with a trailing underscore (not eligible for slot
    lookup). Returns an absolute path for an explicit next-run load.
    """
    from safetensors.torch import save_file

    if isinstance(clip_index, bool) or not 0 <= clip_index <= 9999:
        raise OmniClientError("MiniMax H3 clip_index must be 0..9999")
    if video.ndim != 5 or video.shape[0] != 1 or audio.ndim != 3 or audio.shape[:2] != (2, 32):
        raise OmniClientError("MiniMax H3 expected [1,C,T,H,W] video and [2,32,A] audio latents")
    if not filename_prefix or os.path.isabs(filename_prefix):
        raise OmniClientError("MiniMax H3 filename_prefix must be relative to the output root")
    base = _inside(root, filename_prefix)
    folder, stem = os.path.split(base)
    if not stem or stem in (".", ".."):
        raise OmniClientError("MiniMax H3 filename_prefix must include a file stem")
    os.makedirs(folder, exist_ok=True)
    if clip_index:
        dest = f"{base}_{clip_index:05d}.safetensors"
    else:
        counter = 1
        while os.path.exists(f"{base}_{counter:05d}_.safetensors"):
            counter += 1
        dest = f"{base}_{counter:05d}_.safetensors"
    temp = dest + ".tmp"
    try:
        save_file(
            {
                "video": video.detach().cpu().contiguous(),
                # ComfyUI's nested H3 audio VAE stream is [1,32,2,T];
                # vLLM-Omni uses [2,32,T] internally.
                "audio": audio.detach().permute(1, 0, 2).unsqueeze(0).cpu().contiguous(),
            },
            temp,
            metadata={"format": "h3_motion_context_av_v1"},
        )
        try:
            os.replace(temp, dest)
        except OSError:
            gc.collect()  # Windows mmap readers may need to release the slot.
            os.replace(temp, dest)
    finally:
        if os.path.exists(temp):
            os.remove(temp)
    return dest


def load_motion_context_latent(
    root: str | os.PathLike[str],
    latent_path: str,
    *,
    clip_index: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load one saved AV pair; slot zero disables context without disk access.

    An explicit file ignores the positive slot number; a folder selects
    ``*_00001.safetensors`` and never an auto-numbered ``*_00001_`` run.
    """
    if isinstance(clip_index, bool) or not 0 <= clip_index <= 9999:
        raise OmniClientError("MiniMax H3 clip_index must be 0..9999")
    if clip_index == 0:
        return None
    from safetensors.torch import load_file

    path = _inside(root, latent_path)
    if os.path.isdir(path):
        endings = (f"_{clip_index:05d}.safetensors", f"_clip{clip_index:03d}.safetensors")
        choices = [
            _inside(root, os.path.relpath(os.path.join(path, name), root))
            for name in os.listdir(path)
            if name.endswith(endings) and _SLOT.search(name)
        ]
        if not choices:
            raise FileNotFoundError(f"no H3 motion context clip slot {clip_index} in {path}")
        path = max(choices, key=os.path.getmtime)
    elif not os.path.isfile(path):
        raise FileNotFoundError(path)
    data = load_file(path)
    if "video" not in data or "audio" not in data:
        raise OmniClientError("MiniMax H3 motion context file must contain video and audio")
    video, audio = data["video"].contiguous().clone(), data["audio"].contiguous().clone()
    if audio.ndim == 4 and audio.shape[:3] == (1, 32, 2):
        audio = audio.squeeze(0).permute(1, 0, 2).contiguous()
    if video.ndim != 5 or audio.ndim != 3 or audio.shape[:2] != (2, 32):
        raise OmniClientError("MiniMax H3 saved AV latent has invalid stream shapes")
    return video, audio
