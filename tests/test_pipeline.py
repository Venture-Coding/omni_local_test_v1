#!/usr/bin/env python3
"""
test_pipeline.py — Smoke tests for the Qwen2.5-Omni pipeline.

Tests environment, audio utils, and config — does NOT load the model.
Run the model test separately once weights are downloaded.

Usage:
    cd /Users/s748779/omni
    source .venv/bin/activate
    python tests/test_pipeline.py
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

PASSED = []
FAILED = []


def section(title: str):
    print(f"\n{'─' * 50}")
    print(f"  {title}")
    print("─" * 50)


def run(label: str, fn):
    try:
        fn()
        PASSED.append(label)
        print(f"  ✅  {label}")
    except Exception as e:
        FAILED.append(label)
        print(f"  ❌  {label}  ({e})")


# ── 1. Core imports ───────────────────────────────────────────────────────────
section("1. Core imports")


def t_torch_mps():
    assert torch.backends.mps.is_available(), "MPS not available"


def t_qwen_classes():
    from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
    assert Qwen2_5OmniForConditionalGeneration is not None
    assert Qwen2_5OmniProcessor is not None


def t_qwen_omni_utils():
    from qwen_omni_utils import process_mm_info
    assert process_mm_info is not None


def t_audio_libs():
    import soundfile as sf
    import librosa
    assert sf.__version__
    assert librosa.__version__


def t_numpy_version():
    major = int(np.__version__.split(".")[0])
    assert major < 2, f"numpy {np.__version__} >= 2.0 may break audio libs"


run("torch import + MPS available", t_torch_mps)
run("transformers Qwen2.5-Omni classes", t_qwen_classes)
run("qwen_omni_utils.process_mm_info", t_qwen_omni_utils)
run("soundfile + librosa", t_audio_libs)
run("numpy < 2.0", t_numpy_version)


# ── 2. Config ─────────────────────────────────────────────────────────────────
section("2. Config")


def t_config_mac():
    from src.config import get_config, DeviceProfile
    cfg = get_config("mac_mps")
    assert cfg.model.profile == DeviceProfile.MAC_MPS
    assert cfg.model.torch_dtype == torch.float16
    assert cfg.model.attn_implementation == "sdpa"
    assert "3B" in str(cfg.model.model_local_path)


def t_config_cuda():
    from src.config import get_config, DeviceProfile
    cfg = get_config("cuda_prod")
    assert cfg.model.profile == DeviceProfile.CUDA_PROD
    assert cfg.model.torch_dtype == torch.bfloat16
    assert cfg.model.attn_implementation == "flash_attention_2"
    assert "30B" in str(cfg.model.model_local_path)


def t_config_output_dirs():
    from src.config import AUDIO_INPUT_DIR, AUDIO_OUTPUT_DIR
    assert "audio/input" in str(AUDIO_INPUT_DIR)
    assert "audio/output" in str(AUDIO_OUTPUT_DIR)


run("get_config mac_mps", t_config_mac)
run("get_config cuda_prod", t_config_cuda)
run("config output dirs correct", t_config_output_dirs)


# ── 3. Audio utilities ────────────────────────────────────────────────────────
section("3. Audio utilities")


def t_generate_test_tone():
    import soundfile as sf
    from src.utils import generate_test_tone
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tone.wav"
        generate_test_tone(output_path=path, duration=1.0)
        audio, sr = sf.read(str(path))
        assert sr == 16000
        assert len(audio) == 16000
        assert -1.0 <= float(audio.max()) <= 1.0


def t_load_audio():
    import soundfile as sf
    from src.utils import load_audio
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.wav"
        data = (np.sin(np.linspace(0, 2 * np.pi, 16000)) * 0.5).astype(np.float32)
        sf.write(str(path), data, samplerate=16000)
        audio, sr = load_audio(path, target_sr=16000)
        assert sr == 16000
        assert len(audio) > 0
        assert audio.dtype == np.float32


def t_load_audio_resample():
    import soundfile as sf
    from src.utils import load_audio
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test44k.wav"
        data = (np.sin(np.linspace(0, 2 * np.pi, 44100)) * 0.5).astype(np.float32)
        sf.write(str(path), data, samplerate=44100)
        audio, sr = load_audio(path, target_sr=16000)
        assert sr == 16000
        assert abs(len(audio) - 16000) < 100  # within 100 samples after resample


def t_save_audio_tensor():
    import soundfile as sf
    from src.utils import save_audio
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "out.wav"
        tensor = torch.zeros(24000)  # 1s silence
        saved = save_audio(tensor, path=path, sample_rate=24000)
        assert saved.exists()
        audio, sr = sf.read(str(saved))
        assert sr == 24000


def t_fix_mps_dtypes():
    from src.utils import fix_mps_dtypes
    inputs = {
        "input_ids": torch.ones(1, 10, dtype=torch.long),
        "attention_mask": torch.ones(1, 10, dtype=torch.bfloat16),
        "audio_features": torch.zeros(1, 80, 3000, dtype=torch.bfloat16),
    }
    fixed = fix_mps_dtypes(inputs)
    assert fixed["input_ids"].dtype == torch.long           # unchanged
    assert fixed["attention_mask"].dtype == torch.float16   # cast
    assert fixed["audio_features"].dtype == torch.float16   # cast


def t_get_device():
    from src.utils import get_device
    device = get_device()
    assert device.type in ("mps", "cuda", "cpu"), f"Unknown device: {device.type}"
    import platform
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert device.type == "mps", f"Expected MPS on Apple Silicon, got {device.type}"
    # On Windows/Linux: CUDA or CPU is correct — not a failure


run("generate_test_tone writes valid WAV", t_generate_test_tone)
run("load_audio reads WAV correctly", t_load_audio)
run("load_audio resamples 44kHz → 16kHz", t_load_audio_resample)
run("save_audio from tensor", t_save_audio_tensor)
run("fix_mps_dtypes casts bfloat16 → float16", t_fix_mps_dtypes)
run("get_device returns MPS on Apple Silicon", t_get_device)


# ── Summary ───────────────────────────────────────────────────────────────────
section("Summary")
total = len(PASSED) + len(FAILED)
print(f"\n  Passed : {len(PASSED)}/{total}")
if FAILED:
    print(f"  Failed : {len(FAILED)}/{total}")
    for f in FAILED:
        print(f"    ✗  {f}")
    print()
    sys.exit(1)
else:
    print("\n  ALL TESTS PASSED ✅")
    print("  Environment is ready — run: python scripts/download_model.py\n")
    sys.exit(0)
