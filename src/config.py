"""
config.py — Centralised configuration for the Qwen2.5-Omni audio pipeline.

Handles both Mac MPS (development) and CUDA (production) profiles.
Switch environments by changing ACTIVE_PROFILE or setting the
OMNI_PROFILE env variable:
    export OMNI_PROFILE=cuda_prod
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
AUDIO_INPUT_DIR = ROOT / "audio" / "input"
AUDIO_OUTPUT_DIR = ROOT / "audio" / "output"


class DeviceProfile(Enum):
    MAC_MPS = "mac_mps"          # Apple Silicon — float16, no flash-attn
    CUDA_PROD = "cuda_prod"      # CUDA GPU — bfloat16, flash-attn 2


@dataclass
class ModelConfig:
    # ── Model identity ────────────────────────────────────────────────────────
    model_id: str = "Qwen/Qwen2.5-Omni-3B"
    model_local_path: Path = MODELS_DIR / "Qwen2.5-Omni-3B"

    # ── Device ────────────────────────────────────────────────────────────────
    profile: DeviceProfile = DeviceProfile.MAC_MPS

    # ── Dtype: MPS needs float16, CUDA works with bfloat16 ───────────────────
    @property
    def torch_dtype(self):
        import torch
        return torch.float16 if self.profile == DeviceProfile.MAC_MPS else torch.bfloat16

    # ── Attention: flash_attention_2 is CUDA-only ─────────────────────────────
    @property
    def attn_implementation(self):
        return "sdpa" if self.profile == DeviceProfile.MAC_MPS else "flash_attention_2"

    # ── device_map: MPS doesn't support "auto", use None (sequential loading) ─
    @property
    def device_map(self):
        # MPS can't use device_map="auto" without disk offloading
        return None if self.profile == DeviceProfile.MAC_MPS else "auto"

    # ── Generation ───────────────────────────────────────────────────────────
    thinker_max_new_tokens: int = 512
    thinker_do_sample: bool = False

    # ── Audio output ─────────────────────────────────────────────────────────
    speaker: str = "Ethan"            # Available: Ethan, Chelsie
    output_sample_rate: int = 24000   # Qwen2.5-Omni native output rate
    return_audio: bool = True


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)

    # ── System prompt ─────────────────────────────────────────────────────────
    # IMPORTANT: This exact prompt is required for audio output to work!
    system_prompt: str = (
        "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
        "capable of perceiving auditory and visual inputs, as well as generating text and speech."
    )

    # ── Paths ─────────────────────────────────────────────────────────────────
    audio_input_dir: Path = AUDIO_INPUT_DIR
    audio_output_dir: Path = AUDIO_OUTPUT_DIR


def get_config(profile: str | None = None) -> PipelineConfig:
    """
    Return a PipelineConfig for the given profile name.
    Reads OMNI_PROFILE env variable if profile arg is None.

    Usage:
        cfg = get_config()                   # auto-detect from env
        cfg = get_config("mac_mps")          # explicit Mac profile
        cfg = get_config("cuda_prod")        # explicit CUDA profile
    """
    resolved = profile or os.environ.get("OMNI_PROFILE", "mac_mps")

    if resolved == DeviceProfile.CUDA_PROD.value:
        return PipelineConfig(
            model=ModelConfig(
                model_id="Qwen/Qwen3-Omni-30B-A3B-Instruct",
                model_local_path=MODELS_DIR / "Qwen3-Omni-30B-A3B-Instruct",
                profile=DeviceProfile.CUDA_PROD,
                device_map="auto",
                thinker_max_new_tokens=1024,
            )
        )

    # Default: Mac MPS
    return PipelineConfig(
        model=ModelConfig(
            profile=DeviceProfile.MAC_MPS,
        )
    )
