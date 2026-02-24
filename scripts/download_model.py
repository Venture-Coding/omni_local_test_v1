#!/usr/bin/env python3
"""
download_model.py — Download Qwen2.5-Omni-3B-Instruct weights.

Tries multiple sources in order:
  1. ModelScope (modelscope.cn) — Alibaba's own platform, no HF needed
  2. HuggingFace Hub              — fallback if ModelScope is inaccessible
  3. Manual git-lfs clone         — printed as final fallback instructions

⚠️  NETWORK NOTE:
    This script requires access to at least one of:
      • https://www.modelscope.cn  (preferred)
      • https://huggingface.co     (fallback)
    If your corporate network blocks both, download on a personal
    network (home wifi / mobile hotspot) and copy the folder to:
      /Users/s748779/omni/models/Qwen2.5-Omni-3B-Instruct/

Run once before first use:
    cd /Users/s748779/omni
    source .venv/bin/activate
    python scripts/download_model.py
"""

import sys
from pathlib import Path

# Ensure src is importable when run from project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import MODELS_DIR

MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
LOCAL_DIR = MODELS_DIR / "Qwen2.5-Omni-3B"


def main():
    print("=" * 60)
    print("  Downloading Qwen2.5-Omni-3B")
    print("=" * 60)
    print(f"  Dest    : {LOCAL_DIR}")
    print(f"  Size    : ~6 GB  (expect 5–10 min on fast broadband)")
    print()

    LOCAL_DIR.mkdir(parents=True, exist_ok=True)

    # ── Strategy 1: ModelScope SDK ────────────────────────────────────────────
    print("  [1/3] Trying ModelScope (modelscope.cn) …")
    if _try_modelscope():
        return

    # ── Strategy 2: HuggingFace Hub ───────────────────────────────────────────
    print("  [2/3] Trying HuggingFace Hub …")
    if _try_huggingface():
        return

    # ── Strategy 3: git-lfs clone ─────────────────────────────────────────────
    print("  [3/3] Trying git-lfs clone from ModelScope …")
    if _try_git_lfs():
        return

    # ── All failed: print manual instructions ─────────────────────────────────
    _print_manual_instructions()
    sys.exit(1)


def _try_modelscope() -> bool:
    try:
        from modelscope import snapshot_download
        result = snapshot_download(
            model_id=MODEL_ID,
            cache_dir=str(MODELS_DIR),
            local_dir=str(LOCAL_DIR),
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
        )
        if _verify():
            print(f"\n✅ Downloaded via ModelScope → {LOCAL_DIR}")
            return True
    except Exception as e:
        print(f"     ModelScope failed: {e}")
    return False


def _try_huggingface() -> bool:
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=MODEL_ID,
            local_dir=str(LOCAL_DIR),
            ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
        )
        if _verify():
            print(f"\n✅ Downloaded via HuggingFace Hub → {LOCAL_DIR}")
            return True
    except Exception as e:
        print(f"     HuggingFace failed: {e}")
    return False


def _try_git_lfs() -> bool:
    import subprocess
    import shutil

    if not shutil.which("git"):
        print("     git not found, skipping")
        return False

    urls = [
        f"https://www.modelscope.cn/qwen/Qwen2.5-Omni-3B.git",
        f"https://modelscope.ai/qwen/Qwen2.5-Omni-3B.git",
    ]
    for url in urls:
        try:
            env = {**__import__("os").environ, "GIT_LFS_SKIP_SMUDGE": "0"}
            result = subprocess.run(
                ["git", "clone", url, str(LOCAL_DIR)],
                capture_output=True, text=True, timeout=3600, env=env
            )
            if result.returncode == 0 and _verify():
                print(f"\n✅ Downloaded via git-lfs → {LOCAL_DIR}")
                return True
            else:
                print(f"     git clone from {url} failed")
        except Exception as e:
            print(f"     git clone error: {e}")
    return False


def _verify() -> bool:
    """Check minimum required files exist after download."""
    expected = ["config.json", "tokenizer_config.json", "special_tokens_map.json"]
    missing = [f for f in expected if not (LOCAL_DIR / f).exists()]
    if missing:
        print(f"  ⚠️  Incomplete download — missing: {missing}")
        return False

    shards = sorted(LOCAL_DIR.glob("*.safetensors"))
    print(f"\n  ✅ Verified download")
    print(f"     Directory : {LOCAL_DIR}")
    print(f"     Safetensors shards: {len(shards)}")
    for s in shards:
        size_gb = s.stat().st_size / (1024 ** 3)
        print(f"       {s.name:45s}  {size_gb:.2f} GB")
    return True


def _print_manual_instructions():
    print("\n" + "=" * 60)
    print("  ⚠️  Automated download failed")
    print("  All model hosting endpoints appear blocked.")
    print("=" * 60)
    print("""
OPTION A — Download on a personal network (recommended)
─────────────────────────────────────────────────────────
  1. Connect to home wifi or mobile hotspot
  2. Run this script again:
       source .venv/bin/activate
       python scripts/download_model.py

  Or download manually:
       pip install huggingface_hub
       huggingface-cli download Qwen/Qwen2.5-Omni-3B \\
           --local-dir ./models/Qwen2.5-Omni-3B

OPTION B — Manual git-lfs clone
─────────────────────────────────────────────────────────
  # From HuggingFace (requires git-lfs):
  git lfs install
  git clone https://huggingface.co/Qwen/Qwen2.5-Omni-3B \\
      ./models/Qwen2.5-Omni-3B

  # From ModelScope:
  git clone https://www.modelscope.cn/qwen/Qwen2.5-Omni-3B.git \\
      ./models/Qwen2.5-Omni-3B

OPTION C — Ask IT to whitelist these CDN domains
─────────────────────────────────────────────────────────
  • huggingface.co
  • cdn-lfs-us-1.huggingface.co
  • www.modelscope.cn

  After whitelisting, re-run this script.

TARGET DIRECTORY (where to put files):
  /Users/s748779/omni/models/Qwen2.5-Omni-3B/

MINIMUM FILES NEEDED:
  config.json, tokenizer_config.json, special_tokens_map.json
  + all .safetensors weight files (~4-5 shards, ~6GB total)
""")

if __name__ == "__main__":
    main()
