# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded H3 windows with synchronized latent-tail guides and global AV RoPE positions.

The guide/discard/append algorithm follows ComfyUI-Minimax-H3-Continuation:
https://github.com/ttulttul/ComfyUI-Minimax-H3-Continuation
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from vllm.logger import init_logger

from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.models.minimax_h3.long_video import resolve_long_video_mode

from .packed_tokens import minimax_h3_pack_audio_latent, minimax_h3_patchify_video_latent

logger = init_logger(__name__)


def _video_t(frames: int) -> int:
    return (frames - 5) // 17 * 5 + 2


def _audio_t(frame_boundary: int) -> int:
    return round(frame_boundary * 5 / 3)


@dataclass(frozen=True)
class ContinuationWindow:
    start: int
    end: int
    overlap: int

    @property
    def audio_start(self) -> int:
        return _audio_t(self.start)

    @property
    def audio_end(self) -> int:
        return _audio_t(self.end)

    @property
    def overlap_audio_t(self) -> int:
        return _audio_t(self.start + self.overlap) - self.audio_start


@dataclass(frozen=True)
class LatentPrefix:
    """Clean latents of an earlier clip that the request's first frames repeat.

    ``start_frame`` places the request on that clip's global frame timeline;
    ``video``/``audio`` are its last ``overlap_frames`` frames of latents. They
    ride as a frame-0 AV timeline guide for every task: it anchors the window to
    the clip far more tightly than a Ref2VA ``latent_guide`` reference.
    """

    video: torch.Tensor  # [1, C, _video_t(overlap_frames), H, W]
    audio: torch.Tensor  # [2, C, overlap audio latents]
    start_frame: int
    overlap_frames: int


def resolve_continuation(extra: Mapping[str, Any], *, task: str, step_execution: bool) -> tuple[int, int] | None:
    mode = resolve_long_video_mode(extra, task)
    if mode == "full":
        return None
    if task != "ref2va" or step_execution:
        raise OmniClientError("MiniMax H3 continuation requires Ref2VA request execution (not step execution)")
    window = extra.get("continuation_window_frames", 277)
    overlap = extra.get("continuation_overlap_frames", 22)
    for name, value in (("window", window), ("overlap", overlap)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 5 or value % 17 != 5:
            raise OmniClientError(f"MiniMax H3 continuation {name} must be an integer on the 17n+5 frame grid")
    if not 107 <= window <= 345 or overlap >= window:
        raise OmniClientError("MiniMax H3 continuation window must be 107..345 frames and exceed its overlap")
    return window, overlap


def plan_continuation_windows(
    total_frames: int,
    window_frames: int,
    overlap_frames: int,
    *,
    first_overlap: int = 0,
    origin: int = 0,
) -> list[ContinuationWindow]:
    """Windows over ``total_frames``, offset onto a global timeline by ``origin``.

    ``first_overlap`` hides the first frames of the first window behind a
    :class:`LatentPrefix`; later windows overlap their predecessor.
    """
    if total_frames < 5 or total_frames % 17 != 5:
        raise ValueError("total_frames must satisfy 17n+5")
    if not 5 <= overlap_frames < window_frames or window_frames % 17 != 5 or overlap_frames % 17 != 5:
        raise ValueError("window and overlap must satisfy 17n+5, with 5 <= overlap < window")
    end = min(total_frames, window_frames)
    if first_overlap and (first_overlap % 17 != 5 or first_overlap >= end):
        raise ValueError("first_overlap must satisfy 17n+5 and leave new frames in the first window")
    windows = [ContinuationWindow(origin, origin + end, first_overlap)]
    while end < total_frames:
        start = end - overlap_frames
        end = min(total_frames, start + window_frames)
        windows.append(ContinuationWindow(origin + start, origin + end, overlap_frames))
    return windows


def latent_guide_args(
    kwargs: Mapping[str, Any],
    video_tail: torch.Tensor,
    audio_tail: torch.Tensor,
    *,
    timeline_guide: bool = False,
) -> dict[str, Any]:
    """Add clean video/audio tail latents covering the window's first overlap frames.

    ``video_tail`` is ``[1, C, overlap_v, H, W]`` on the target canvas and
    ``audio_tail`` is ``[2, C, overlap_audio_t]``. Ref2VA appends them as the
    final ``latent_guide`` reference block; other tasks prepend a frame-0 AV
    timeline guide, which shares that origin and packs ahead of references.
    """
    overlap_v, overlap_audio_t = int(video_tail.shape[2]), int(audio_tail.shape[-1])
    if tuple(video_tail.shape[-2:]) != (kwargs["latent_h"], kwargs["latent_w"]):
        raise OmniClientError("MiniMax H3 latent guide must match the target canvas")
    guide_video = minimax_h3_patchify_video_latent(video_tail, patch_size=(1, 2, 2))
    guide_audio = minimax_h3_pack_audio_latent(audio_tail)
    shape = (overlap_v, kwargs["latent_h"], kwargs["latent_w"])
    if timeline_guide:
        block = {"kind": "video_audio", "frame_index": 0, "ref_audio_t": overlap_audio_t}
        return {
            "guide_blocks": [
                {**block, "latent_t": overlap_v, "latent_h": shape[1], "latent_w": shape[2]},
                *(kwargs.get("guide_blocks") or []),
            ],
            "visual_condition": _join(guide_video, kwargs.get("visual_condition"), first=True),
            "audio_condition": _join(guide_audio, kwargs.get("audio_condition"), first=True),
            "visual_condition_shapes": [shape, *(kwargs.get("visual_condition_shapes") or [])],
            "audio_condition_lengths": [overlap_audio_t, *(kwargs.get("audio_condition_lengths") or [])],
        }
    block = {"kind": "latent_guide", "ref_audio_t": overlap_audio_t}
    return {
        "ref_blocks": [
            *(kwargs.get("ref_blocks") or []),
            {**block, "latent_t": overlap_v, "latent_h": shape[1], "latent_w": shape[2]},
        ],
        "visual_condition": _join(guide_video, kwargs.get("visual_condition"), first=False),
        "audio_condition": _join(guide_audio, kwargs.get("audio_condition"), first=False),
        "visual_condition_shapes": [*(kwargs.get("visual_condition_shapes") or []), shape],
        "audio_condition_lengths": [*(kwargs.get("audio_condition_lengths") or []), overlap_audio_t],
    }


def _join(guide: torch.Tensor, existing: torch.Tensor | None, *, first: bool) -> torch.Tensor:
    if existing is None:
        return guide
    return torch.cat((guide, existing) if first else (existing, guide), dim=0)


def window_args(
    kwargs: Mapping[str, Any],
    window: ContinuationWindow,
    *,
    video_tail: torch.Tensor | None = None,
    audio_tail: torch.Tensor | None = None,
    timeline_guide: bool = False,
    audio_origin: int = 0,
) -> dict[str, Any]:
    """Denoise arguments for one window: global AV clock, window lengths and any tail guide."""
    frames = window.end - window.start
    args = {
        **kwargs,
        "num_frames": frames,
        "latent_t": _video_t(frames),
        "audio_t": window.audio_end - window.audio_start,
        # Keep fractional RoPE units; audio slice indices alone are rounded.
        "temporal_offset": window.start * (40.0 / 24.0),
    }
    source = kwargs.get("locked_audio_rows")
    if source is not None:
        source = source.reshape(2, kwargs["audio_t"], 32)
        args["locked_audio_rows"] = source[
            :, window.audio_start - audio_origin : window.audio_end - audio_origin
        ].reshape(-1, 32)
    if video_tail is not None and audio_tail is not None:
        args.update(latent_guide_args(kwargs, video_tail, audio_tail, timeline_guide=timeline_guide))
    return args


def diffuse_continuation(
    diffuse: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    kwargs: dict[str, Any],
    *,
    window_frames: int,
    overlap_frames: int,
    text_conditioning: Sequence[tuple[torch.Tensor, torch.Tensor]] | None = None,
    prefix: LatentPrefix | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Denoise fresh windows; retain old latents and append only new suffixes.

    Guides are extra condition rows sharing the new target's temporal origin,
    not a masked target prefix. Audio boundaries refer to the cumulative frame
    timeline, preventing per-window rounding from accumulating A/V drift.
    Each window shifts temporal media positions onto that same global timeline
    before RoPE is evaluated; text and static image references remain fixed.

    A ``prefix`` seeds the cumulative latents with an earlier clip's tail: the
    first window repeats it behind a hidden overlap, and the result starts with
    that tail, so callers trim ``prefix.overlap_frames`` after decoding.
    """
    origin = prefix.start_frame if prefix is not None else 0
    windows = plan_continuation_windows(
        kwargs["num_frames"],
        window_frames,
        overlap_frames,
        first_overlap=prefix.overlap_frames if prefix is not None else 0,
        origin=origin,
    )
    if text_conditioning is not None and len(text_conditioning) != len(windows):
        raise OmniClientError("MiniMax H3 requires one text conditioning per continuation window")
    # Different prompts have different prefix lengths. Keep the media clock
    # anchored after the longest prefix so text length cannot shift AV time.
    media_time_origin = max(item[0].shape[0] for item in text_conditioning) if text_conditioning else None
    video, audio = (prefix.video, prefix.audio) if prefix is not None else (None, None)
    for index, window in enumerate(windows):
        overlap_v = _video_t(window.overlap) if window.overlap else 0
        guided = video is not None and audio is not None
        args = window_args(
            kwargs,
            window,
            video_tail=video[:, :, -overlap_v:] if guided else None,
            audio_tail=audio[..., -window.overlap_audio_t :] if guided else None,
            timeline_guide=prefix is not None and index == 0,
            audio_origin=_audio_t(origin),
        )
        if text_conditioning is not None:
            args["text_embeddings"], args["text_tags"] = text_conditioning[index]
            args["media_time_origin"] = media_time_origin
        logger.info(
            "MiniMax H3 continuation window %d/%d: frames [%d, %d), hidden overlap %d, temporal offset %.6f",
            index + 1,
            len(windows),
            window.start,
            window.end,
            window.overlap,
            args["temporal_offset"],
        )
        sampled_video, sampled_audio = diffuse(**args)
        if video is None or audio is None:
            video, audio = sampled_video, sampled_audio
        else:
            video = torch.cat((video, sampled_video[:, :, overlap_v:].to(video.device)), dim=2)
            audio = torch.cat((audio, sampled_audio[..., window.overlap_audio_t :].to(audio.device)), dim=-1)
    assert video is not None and audio is not None
    if video.shape[2] != kwargs["latent_t"] or audio.shape[-1] != kwargs["audio_t"]:
        raise RuntimeError("MiniMax H3 continuation produced inconsistent cumulative AV lengths")
    return video, audio


# Opt-in Motion Context variant. The ordinary continuation above is kept
# unchanged: it uses one AV guide. This variant pins each video latent step at
# its true pixel-frame offset, and places an independent audio tail on the
# target timeline, as in ComfyUI-H3-Motion-Context/nodes.py.
_MOTION_SPANS = (1, 4, 4, 4, 4)
_MOTION_GRID = (124, 107, 90, 73, 56, 39, 22, 5, 1)
_FRAME_RESCALE = 5.0 / 3.0


def motion_context_frames(latent_steps: int) -> int:
    """Pixel frames covered from phase zero by H3's 1,4,4,4,4 VAE cycle."""
    return sum(_MOTION_SPANS[k % 5] for k in range(latent_steps))


def _motion_steps(frames: int) -> int:
    count = 0
    while motion_context_frames(count) < frames:
        count += 1
    if motion_context_frames(count) != frames:
        raise OmniClientError(f"MiniMax H3 motion context {frames} frames cannot be sliced at a latent boundary")
    return count


def encode_motion_context_frames(
    frames: torch.Tensor,
    *,
    encode_video: Callable[[torch.Tensor], torch.Tensor],
    context_length: int = 22,
) -> tuple[torch.Tensor, int]:
    """Pixel fallback: encode the *last* grid-aligned run in a single VAE call.

    ``frames`` is [F,C,H,W]; the callback must return [1,C,T,H/16,W/16].
    The caller supplies vLLM-Omni's video VAE and keeps its device/offload
    context. No implicit resize is attempted: the canvas must match the target.
    """
    available = int(frames.shape[0])
    if frames.ndim != 4 or context_length < 1 or available < 1:
        raise OmniClientError("MiniMax H3 context frames must be a nonempty [F,C,H,W] tensor")
    requested = min(context_length, available)
    span = next((n for n in _MOTION_GRID if n <= requested), None)
    if span is None or span == 1:
        raise OmniClientError("MiniMax H3 motion context needs at least five frames")
    video = encode_video(frames[-span:])
    if video.ndim != 5 or video.shape[0] != 1 or motion_context_frames(int(video.shape[2])) != span:
        raise OmniClientError("MiniMax H3 context VAE output does not cover the selected frame window")
    return video, span


def motion_context_args(
    kwargs: Mapping[str, Any],
    previous_video: torch.Tensor,
    previous_audio: torch.Tensor | None = None,
    *,
    context_length: int = 22,
    audio_context_length: int = 18,
    full_audio_reference: bool = True,
) -> tuple[dict[str, Any], int]:
    """H3 Motion Context: prepare condition rows for an already-sized window.

    Previous sampler latents are [1,C,T,H,W] and [2,32,A]. Use
    ``encode_motion_context_frames`` first for the pixel-only fallback;
    audio may likewise be encoded by the caller's H3 audio VAE. The returned
    dict is suitable for ``_build_denoise_inputs`` in the opt-in pipeline
    variant using ``packed_sequence_new``. Its second value is Trim's head
    length. The original latents are never mutated.
    """
    if previous_video.ndim != 5 or previous_video.shape[0] != 1:
        raise OmniClientError("MiniMax H3 context video must be [1,C,T,H,W]")
    if tuple(previous_video.shape[-2:]) != (kwargs["latent_h"], kwargs["latent_w"]):
        raise OmniClientError("MiniMax H3 context video must match the target latent canvas")
    if context_length < 1 or isinstance(context_length, bool):
        raise OmniClientError("MiniMax H3 context_length must be positive")
    available = motion_context_frames(int(previous_video.shape[2]))
    span = next((n for n in _MOTION_GRID if n <= min(context_length, available)), None)
    if span is None or span == 1:
        raise OmniClientError("MiniMax H3 motion context needs at least five source frames")
    if span >= kwargs["num_frames"]:
        raise OmniClientError("MiniMax H3 context must be shorter than the target clip")
    steps = _motion_steps(span)
    start = int(previous_video.shape[2]) - steps
    if start % 5:
        raise OmniClientError("MiniMax H3 context tail starts outside phase zero of the video VAE")

    blocks: list[dict[str, Any]] = []
    video_rows = []
    offset = 0
    for index in range(start, start + steps):
        blocks.append(
            {
                "kind": "video",
                "frame_index": offset,
                "latent_t": 1,
                "latent_h": kwargs["latent_h"],
                "latent_w": kwargs["latent_w"],
                "ref_audio_t": 0,
            }
        )
        video_rows.append(minimax_h3_patchify_video_latent(previous_video[:, :, index : index + 1], patch_size=(1, 2, 2)))
        offset += _MOTION_SPANS[(index - start) % 5]

    audio_rows = []
    audio_lengths = []
    full_ref_rows = None
    full_ref_t = 0
    ref_blocks = list(kwargs.get("ref_blocks") or [])
    if previous_audio is not None:
        if previous_audio.ndim != 3 or previous_audio.shape[:2] != (2, 32):
            raise OmniClientError("MiniMax H3 context audio must be [2,32,A]")
        if audio_context_length < 0 or isinstance(audio_context_length, bool):
            raise OmniClientError("MiniMax H3 audio_context_length must be nonnegative")
        total_t = int(previous_audio.shape[-1])
        overhang = total_t - available * _FRAME_RESCALE
        if abs(overhang) >= 0.5:
            raise OmniClientError("MiniMax H3 source audio and video grids disagree")
        audio_frames = audio_context_length or span
        rt = min(total_t, round(audio_frames * _FRAME_RESCALE))
        if rt < 1:
            raise OmniClientError("MiniMax H3 context audio window is empty")
        # Match the actual end of source sound, then snap to the integer
        # audio grid of the new clip (including the signed 1/3-step overhang).
        end_coord = round(span * _FRAME_RESCALE + overhang)
        audio_index = (end_coord - rt) / _FRAME_RESCALE
        blocks.append({"kind": "audio", "frame_index": audio_index, "ref_audio_t": rt})
        audio_rows.append(minimax_h3_pack_audio_latent(previous_audio[..., -rt:]))
        audio_lengths.append(rt)
        if full_audio_reference:
            ref_blocks.append({"kind": "audio", "ref_audio_t": total_t})
            full_ref_rows = minimax_h3_pack_audio_latent(previous_audio)
            full_ref_t = total_t

    # Existing guides are retained after the pinned head. As with the ComfyUI
    # node, guides inside the head would conflict with its never-denoised
    # anchors; retain only those at/after the join. Do not silently discard
    # negative audio guides (they may belong to an unrelated timeline).
    old_blocks = list(kwargs.get("guide_blocks") or [])
    visual_shapes = list(kwargs.get("visual_condition_shapes") or [])
    if not visual_shapes and kwargs.get("visual_condition_shape") is not None:
        visual_shapes = [kwargs["visual_condition_shape"]]
    old_audio_lengths = list(kwargs.get("audio_condition_lengths") or [])
    if not old_audio_lengths and kwargs.get("ref_audio_t") is not None:
        old_audio_lengths = [kwargs["ref_audio_t"]]
    old_visual = kwargs.get("visual_condition")
    old_audio = kwargs.get("audio_condition")
    if old_visual is not None:
        video_rows = [row.to(old_visual) for row in video_rows]
    if old_audio is not None:
        audio_rows = [row.to(old_audio) for row in audio_rows]
        if full_ref_rows is not None:
            full_ref_rows = full_ref_rows.to(old_audio)
    if kwargs.get("task") == "fl2va" and kwargs.get("keyframe_frame_indices") and not old_blocks:
        indices = kwargs["keyframe_frame_indices"]
        if len(indices) != len(visual_shapes) or old_visual is None:
            raise OmniClientError("MiniMax H3 FL2VA keyframe condition shapes do not match their anchors")
        kept_rows, kept_shapes = [], []
        cursor = 0
        for index, shape in zip(indices, visual_shapes, strict=True):
            count = shape[0] * (shape[1] // 2) * (shape[2] // 2)
            p = index if index >= 0 else kwargs["num_frames"] + index
            if p >= span:
                old_blocks.append({"kind": "image", "frame_index": p,
                                   "latent_h": shape[1], "latent_w": shape[2]})
                kept_rows.append(old_visual[cursor : cursor + count])
                kept_shapes.append(shape)
            cursor += count
        old_visual = torch.cat(kept_rows) if kept_rows else None
        visual_shapes = kept_shapes
        ref_blocks = []
    if old_blocks:
        kept_blocks, kept_visual, kept_audio = [], [], []
        kept_shapes, kept_lengths = [], []
        visual_cursor = audio_cursor = shape_index = length_index = 0
        for block in old_blocks:
            kind = block["kind"]
            has_video = kind != "audio"
            has_audio = kind in ("audio", "video_audio")
            keep = not has_video or block.get("frame_index", 0) >= span
            if has_video:
                shape = visual_shapes[shape_index]
                shape_index += 1
                count = shape[0] * (shape[1] // 2) * (shape[2] // 2)
                if old_visual is None:
                    raise OmniClientError("MiniMax H3 guide visual rows are missing")
                if keep:
                    kept_visual.append(old_visual[visual_cursor : visual_cursor + count])
                    kept_shapes.append(shape)
                visual_cursor += count
            if has_audio:
                length = old_audio_lengths[length_index]
                length_index += 1
                if old_audio is None:
                    raise OmniClientError("MiniMax H3 guide audio rows are missing")
                if keep:
                    kept_audio.append(old_audio[audio_cursor : audio_cursor + 2 * length])
                    kept_lengths.append(length)
                audio_cursor += 2 * length
            if keep:
                kept_blocks.append(block)
        old_blocks = kept_blocks
        old_visual = (
            torch.cat([*kept_visual, old_visual[visual_cursor:]]) if old_visual is not None else None
        )
        old_audio = torch.cat([*kept_audio, old_audio[audio_cursor:]]) if old_audio is not None else None
        visual_shapes = kept_shapes + visual_shapes[shape_index:]
        old_audio_lengths = kept_lengths + old_audio_lengths[length_index:]
    result = dict(kwargs)
    result.update(
        guide_blocks=blocks + old_blocks,
        ref_blocks=ref_blocks,
        visual_condition=_join(torch.cat(video_rows), old_visual, first=True),
        visual_condition_shapes=[(1, kwargs["latent_h"], kwargs["latent_w"])] * steps + visual_shapes,
        audio_condition=(
            torch.cat([*audio_rows, *([old_audio] if old_audio is not None else []),
                       *([full_ref_rows] if full_ref_rows is not None else [])])
            if audio_rows or full_ref_rows is not None else old_audio
        ),
        audio_condition_lengths=audio_lengths + old_audio_lengths + ([full_ref_t] if full_ref_t else []),
        keyframe_frame_indices=None,
    )
    return result, span


def trim_motion_context(
    video: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    trim_frames: int,
    fps: float = 24.0,
    sample_rate: int = 32000,
    match_tail: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """H3 Motion Context Trim for decoded [B,C,F,H,W] and [...,samples].

    Long audio tails are cut; short ones are zero padded, keeping repeated
    concatenation from accumulating H3's +/- one-third-step audio rounding.
    """
    if video.ndim != 5 or fps <= 0 or sample_rate <= 0:
        raise ValueError("expected decoded [B,C,F,H,W] and positive fps/sample_rate")
    n = int(trim_frames)
    total = int(video.shape[2])
    if isinstance(trim_frames, bool) or n < 0 or n >= total:
        raise ValueError(f"cannot trim {trim_frames} frames from {total}")
    if audio is not None:
        cut = round(n / fps * sample_rate)
        if cut >= audio.shape[-1]:
            raise ValueError("motion context trim would consume all audio")
        audio = audio[..., cut:]
        if match_tail:
            want = round((total - n) / fps * sample_rate)
            audio = torch.nn.functional.pad(audio[..., :want], (0, max(0, want - audio.shape[-1])))
    return video[:, :, n:], audio
