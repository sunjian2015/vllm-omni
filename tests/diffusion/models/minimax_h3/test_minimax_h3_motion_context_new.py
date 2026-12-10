# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contract checks for the opt-in Motion Context pipeline variant."""

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.continuation_new import (
    encode_motion_context_frames,
    motion_context_args,
    trim_motion_context,
)
from vllm_omni.diffusion.models.minimax_h3.latent_cache_new import (
    load_motion_context_latent,
    save_motion_context_latent,
)
from vllm_omni.diffusion.models.minimax_h3.packed_sequence_new import (
    minimax_h3_packed_sequence_ref2va_blocks,
)
from vllm_omni.errors import OmniClientError

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _source(frames=39):
    steps = (frames - 5) // 17 * 5 + 2
    return (
        torch.arange(steps).float().reshape(1, 1, steps, 1, 1).expand(1, 24, steps, 4, 4).clone(),
        torch.arange(round(frames * 5 / 3)).float().reshape(1, 1, -1).expand(2, 32, -1).clone(),
    )


def test_motion_context_pins_each_step_and_end_aligns_audio():
    video, audio = _source()
    args, trim = motion_context_args(
        {"latent_h": 4, "latent_w": 4, "num_frames": 56, "task": "t2va"}, video, audio
    )
    assert trim == 22
    assert [b["frame_index"] for b in args["guide_blocks"][:-1]] == [0, 1, 5, 9, 13, 17, 18]
    assert args["guide_blocks"][-1]["kind"] == "audio"
    assert args["ref_blocks"] == [{"kind": "audio", "ref_audio_t": 65}]
    assert args["audio_condition_lengths"] == [30, 65]
    layout = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=3, latent_t=17, latent_h=4, latent_w=4, audio_t=round(56 * 5 / 3),
        ref_blocks=args["ref_blocks"], guide_blocks=args["guide_blocks"],
    )
    pos = layout["img_position_ids"]
    visual = layout["img_pos"]
    guides = visual[~layout["update_mask"]]
    target = visual[layout["update_mask"]]
    offsets = torch.tensor([0, 1, 5, 9, 13, 17, 18], dtype=torch.float64) * 5 / 3
    torch.testing.assert_close(pos[guides[::4], 0] - pos[target[0], 0], offsets)
    audio_positions = layout["audio_pos"]
    guided_audio = audio_positions[~layout["audio_update_mask"]][: 2 * 30]
    # The timeline audio window ends at frame 22's snapped 37th audio step.
    assert pos[guided_audio, 0].max() + 1 - pos[target[0], 0] == pytest.approx(37)


def test_motion_context_preserves_last_frame_anchor_and_drops_head_anchor():
    video, _ = _source()
    rows = torch.cat((torch.ones(4, 96), torch.full((4, 96), 2.0)))
    args, trim = motion_context_args(
        {
            "latent_h": 4, "latent_w": 4, "num_frames": 56, "task": "fl2va",
            "visual_condition": rows, "visual_condition_shapes": [(1, 4, 4)] * 2,
            "keyframe_frame_indices": [0, -1],
        },
        video,
    )
    assert trim == 22
    assert args["guide_blocks"][-1]["frame_index"] == 55
    assert args["keyframe_frame_indices"] is None
    torch.testing.assert_close(args["visual_condition"][-4:], torch.full((4, 96), 2.0))


def test_fractional_negative_audio_anchor_and_phase_rejection():
    video, audio = _source()
    args, _ = motion_context_args(
        {"latent_h": 4, "latent_w": 4, "num_frames": 56, "task": "ref2va"},
        video, audio, audio_context_length=39,
    )
    assert args["guide_blocks"][-1]["frame_index"] == pytest.approx(-16.8)
    layout = minimax_h3_packed_sequence_ref2va_blocks(
        text_len=3, latent_t=17, latent_h=4, latent_w=4, audio_t=93,
        ref_blocks=args["ref_blocks"], guide_blocks=args["guide_blocks"],
    )
    audio_pos = layout["audio_pos"]
    first = audio_pos[~layout["audio_update_mask"]][: 2 * 65]
    video_pos = layout["img_pos"][layout["update_mask"]][0]
    assert layout["img_position_ids"][first, 0].max() + 1 - layout["img_position_ids"][video_pos, 0] == pytest.approx(37)
    with pytest.raises(OmniClientError, match="phase zero"):
        motion_context_args(
            {"latent_h": 4, "latent_w": 4, "num_frames": 56},
            video[:, :, :-1], audio,
        )


def test_pixel_fallback_uses_last_grid_aligned_run_and_trim_matches_audio():
    frames = torch.arange(26).reshape(26, 1, 1, 1).float()
    seen = []

    def encode(tail):
        seen.append(tail.flatten().tolist())
        return torch.zeros(1, 24, 7, 4, 4)

    _, span = encode_motion_context_frames(frames, encode_video=encode, context_length=25)
    assert span == 22 and seen[0] == [float(x) for x in range(4, 26)]
    video = torch.zeros(1, 3, 56, 4, 4)
    for length in (round(56 / 24 * 32000) + 100, round(56 / 24 * 32000) - 100):
        audio = torch.ones(2, length)
        result, sound = trim_motion_context(video, audio, trim_frames=22)
        assert result.shape[2] == 34
        assert sound.shape[-1] == round(34 / 24 * 32000)
    with pytest.raises(ValueError):
        trim_motion_context(video, None, trim_frames=56)


def test_save_load_comfy_av_slot_and_path_containment(tmp_path):
    pytest.importorskip("safetensors")
    video, audio = _source()
    path = save_motion_context_latent(tmp_path, "chain/clip", video, audio, clip_index=1)
    assert path.endswith("clip_00001.safetensors")
    assert load_motion_context_latent(tmp_path, "chain", clip_index=0) is None
    loaded_video, loaded_audio = load_motion_context_latent(tmp_path, "chain", clip_index=1)
    torch.testing.assert_close(loaded_video, video)
    torch.testing.assert_close(loaded_audio, audio)
    from safetensors.torch import load_file

    assert load_file(path)["audio"].shape == (1, 32, 2, audio.shape[-1])
    with pytest.raises(OmniClientError):
        load_motion_context_latent(tmp_path, "../elsewhere", clip_index=1)
    with pytest.raises(OmniClientError):
        save_motion_context_latent(tmp_path, "../escape", video, audio, clip_index=1)
