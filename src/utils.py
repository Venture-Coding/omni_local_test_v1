"""
utils.py — Audio I/O helpers, MPS dtype fixes, and diagnostic tools.
"""

import logging
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)


# ── Audio I/O ─────────────────────────────────────────────────────────────────

def load_audio(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """
    Load any audio file and resample to target_sr.
    Supports WAV, FLAC, MP3, OGG via soundfile + librosa fallback.

    Returns:
        (audio_array float32, sample_rate)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:
        # Fallback to librosa for formats soundfile can't handle (mp3 etc.)
        import librosa
        audio, sr = librosa.load(str(path), sr=None, mono=True)

    # Convert stereo to mono
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != target_sr:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return audio.astype(np.float32), sr


def save_audio(
    audio: np.ndarray | torch.Tensor,
    path: str | Path,
    sample_rate: int = 24000,
) -> Path:
    """
    Save audio tensor or numpy array to a WAV file.
    Handles MPS/CUDA tensors by moving to CPU first.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(audio, torch.Tensor):
        audio = audio.reshape(-1).detach().cpu().float().numpy()

    audio = audio.reshape(-1).astype(np.float32)

    # Clip to [-1, 1] to prevent WAV clipping artifacts
    audio = np.clip(audio, -1.0, 1.0)

    sf.write(str(path), audio, samplerate=sample_rate, subtype="PCM_16")
    logger.info("Saved audio → %s  (%.2fs @ %dHz)", path, len(audio) / sample_rate, sample_rate)
    return path


def generate_test_tone(
    output_path: str | Path = "test_input.wav",
    duration: float = 2.0,
    frequency: float = 440.0,
    sample_rate: int = 16000,
) -> Path:
    """Generate a simple sine-wave WAV for pipeline smoke testing."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    tone = (np.sin(2 * np.pi * frequency * t) * 0.5).astype(np.float32)
    path = Path(output_path)
    sf.write(str(path), tone, samplerate=sample_rate)
    logger.info("Test tone written → %s", path)
    return path


# ── MPS Compatibility Helpers ─────────────────────────────────────────────────

def fix_mps_dtypes(inputs: dict) -> dict:
    """
    Apple MPS does not support bfloat16.
    Cast all bfloat16 tensors in the inputs dict to float16.
    Safe no-op on CUDA (where bfloat16 is fine).
    """
    fixed = {}
    for key, val in inputs.items():
        if isinstance(val, torch.Tensor) and val.dtype == torch.bfloat16:
            fixed[key] = val.to(torch.float16)
        else:
            fixed[key] = val
    return fixed


def get_device() -> torch.device:
    """Return best available device: MPS > CUDA > CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def free_device_cache(device: torch.device) -> None:
    """Release device memory cache to prevent OOM on repeated calls."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


# ── Diagnostics ───────────────────────────────────────────────────────────────

def print_environment_summary() -> None:
    """Print a concise environment summary to stdout."""
    import platform
    import transformers
    import soundfile
    import librosa

    device = get_device()

    print("=" * 55)
    print("  Qwen2.5-Omni Pipeline — Environment Summary")
    print("=" * 55)
    print(f"  Platform     : {platform.platform()}")
    print(f"  Python       : {platform.python_version()}")
    print(f"  PyTorch      : {torch.__version__}")
    print(f"  Transformers : {transformers.__version__}")
    print(f"  soundfile    : {soundfile.__version__}")
    print(f"  librosa      : {librosa.__version__}")
    print(f"  Active device: {device}")
    if device.type == "mps":
        print(f"  MPS built    : {torch.backends.mps.is_built()}")
    elif device.type == "cuda":
        print(f"  CUDA devices : {torch.cuda.device_count()}")
        print(f"  CUDA version : {torch.version.cuda}")
    print("=" * 55)
