#!/usr/bin/env python3
"""
main.py — CLI entry point for the Qwen2.5-Omni audio pipeline.

Usage examples:
    # Basic: audio file in, get response.wav out
    python main.py audio/input/my_question.wav

    # With custom output path
    python main.py audio/input/my_question.wav --output audio/output/answer.wav

    # Text-only (no audio output generated)
    python main.py audio/input/my_question.wav --no-audio

    # Custom system prompt
    python main.py audio/input/my_question.wav --prompt "You are a pirate assistant."

    # Use a test tone (no mic needed)
    python main.py --test-tone
"""

import argparse
import logging
import sys
import time
from pathlib import Path

# Project root on path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.config import get_config
from src.pipeline import OmniPipeline
from src.utils import generate_test_tone, print_environment_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Qwen2.5-Omni-3B  ·  Audio-In → Audio-Out pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Path to input audio file (WAV, FLAC, MP3)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output WAV path (default: audio/output/response_<ts>.wav)",
    )
    parser.add_argument(
        "--prompt", "-p",
        default=None,
        help="Override system prompt",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Return text only, skip audio generation",
    )
    parser.add_argument(
        "--test-tone",
        action="store_true",
        help="Generate a synthetic test tone and run it through the pipeline",
    )
    parser.add_argument(
        "--env-check",
        action="store_true",
        help="Print environment summary and exit (no model loaded)",
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=["mac_mps", "cuda_prod"],
        help="Device profile (default: mac_mps)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # ── Env check only ────────────────────────────────────────────────────────
    if args.env_check:
        print_environment_summary()
        return 0

    # ── Resolve input audio ───────────────────────────────────────────────────
    if args.test_tone:
        tone_path = ROOT / "audio" / "input" / "test_tone.wav"
        generate_test_tone(output_path=tone_path)
        input_path = tone_path
        logger.info("Using generated test tone: %s", input_path)
    elif args.input:
        input_path = Path(args.input)
    else:
        print("❌ Provide an input audio file or use --test-tone")
        print("   Run with --help for usage.")
        return 1

    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}")
        return 1

    # ── Build config ──────────────────────────────────────────────────────────
    cfg = get_config(args.profile)
    if args.no_audio:
        cfg.model.return_audio = False

    # ── Check model weights exist ─────────────────────────────────────────────
    model_path = cfg.model.model_local_path
    if not model_path.exists():
        print(f"\n❌ Model weights not found at: {model_path}")
        print("   Download them first:")
        print("     source .venv/bin/activate")
        print("     python scripts/download_model.py")
        return 1

    # ── Run pipeline ──────────────────────────────────────────────────────────
    print(f"\n🎤 Input  : {input_path}")
    print(f"🤖 Model  : {model_path.name}")
    print()

    pipeline = OmniPipeline(config=cfg)

    try:
        result = pipeline.process(
            input_audio_path=input_path,
            system_prompt=args.prompt,
            output_path=args.output,
        )

        print("\n" + "─" * 55)
        print(f"📝 Text response  : {result['text']}")
        print(f"⏱  Latency        : {result['latency_s']}s")
        if result["audio_path"]:
            print(f"🔊 Audio saved    : {result['audio_path']}")
        print("─" * 55 + "\n")

        return 0

    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 0
    except Exception as e:
        logger.exception("Pipeline error: %s", e)
        return 1
    finally:
        pipeline._cleanup()


if __name__ == "__main__":
    sys.exit(main())
