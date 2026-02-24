"""
pipeline.py — Qwen2.5-Omni Audio-In > Audio-Out pipeline.

Designed to be backend-agnostic:
  • Mac M2/M3 (MPS, float16)  — development
  • CUDA GPU  (bfloat16, flash-attn2) — production

The public API is a single class: OmniPipeline
    pipeline = OmniPipeline()
    result   = pipeline.process("input.wav")
"""

import logging
import time
from pathlib import Path
from typing import Optional, Any

import torch

from .config import PipelineConfig, get_config
from .utils import fix_mps_dtypes, free_device_cache, save_audio

logger = logging.getLogger(__name__)


class OmniPipeline:
    """
    Audio-In → (Text + Audio)-Out pipeline backed by Qwen2.5-Omni-3B.

    Lazy-loads the model on first call to .process() or via .initialize().
    """

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.cfg = config or get_config()
        self.model: Any = None  # Will be Qwen2_5OmniForConditionalGeneration
        self.processor: Any = None  # Will be Qwen2_5OmniProcessor
        self._device: Optional[torch.device] = None
        self._initialized = False

    # ── Initialisation ────────────────────────────────────────────────────────

    def initialize(self) -> None:
        """Load model + processor into memory. Safe to call multiple times."""
        if self._initialized:
            return

        model_cfg = self.cfg.model
        model_path = str(model_cfg.model_local_path)

        logger.info("Loading processor from  : %s", model_path)
        t0 = time.perf_counter()

        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor  # type: ignore

        self.processor = Qwen2_5OmniProcessor.from_pretrained(  # type: ignore
            model_path,
            local_files_only=True,   # never reach out to the network at runtime
        )

        logger.info("Loading model weights   : %s  (dtype=%s)", model_path, model_cfg.torch_dtype)

        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(  # type: ignore
            model_path,
            torch_dtype=model_cfg.torch_dtype,
            device_map=model_cfg.device_map,
            attn_implementation=model_cfg.attn_implementation,
            local_files_only=True,
        )

        self.model.eval()

        # Resolve the actual device after device_map placement
        self._device = next(self.model.parameters()).device
        logger.info("Model on device        : %s", self._device)
        logger.info("Load time              : %.1fs", time.perf_counter() - t0)

        self._initialized = True

    # ── Core process method ───────────────────────────────────────────────────

    def process(
        self,
        input_audio_path: str | Path,
        system_prompt: Optional[str] = None,
        output_path: Optional[str | Path] = None,
    ) -> dict:
        """
        Run one audio-in / audio-out inference pass.

        Args:
            input_audio_path : Path to input WAV/FLAC/MP3 file.
            system_prompt    : Override the default system prompt.
            output_path      : Where to write the response WAV.
                               Defaults to audio/output/response_<timestamp>.wav

        Returns:
            {
                "text"       : str   — model's text response,
                "audio_path" : Path  — saved output WAV (or None),
                "latency_s"  : float — wall-clock seconds,
            }
        """
        if not self._initialized or self.processor is None:
            self.initialize()

        input_audio_path = Path(input_audio_path)
        if not input_audio_path.exists():
            raise FileNotFoundError(f"Input audio not found: {input_audio_path}")

        prompt_text = system_prompt or self.cfg.system_prompt
        model_cfg = self.cfg.model

        # ── Build message structure ───────────────────────────────────────────
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": prompt_text}],
            },
            {
                "role": "user",
                "content": [{"type": "audio", "audio": str(input_audio_path)}],
            },
        ]

        # ── Tokenise + prepare multimodal inputs ─────────────────────────────
        from qwen_omni_utils import process_mm_info

        text_prompt = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )

        audios, images, videos, _ = process_mm_info(messages, use_audio_in_video=False)

        inputs = self.processor(
            text=text_prompt,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )

        # Move tensors to model device
        inputs = {k: v.to(self._device) if isinstance(v, torch.Tensor) else v
                  for k, v in inputs.items()}

        # ── MPS dtype fix: cast bfloat16 → float16 ───────────────────────────
        if self._device is not None and self._device.type == "mps":
            inputs = fix_mps_dtypes(inputs)

        # ── Generate ─────────────────────────────────────────────────────────
        t0 = time.perf_counter()
        logger.info("Generating response …")

        with torch.no_grad():
            result = self.model.generate(
                **inputs,
                speaker=model_cfg.speaker,
                thinker_return_dict_in_generate=True,
                thinker_max_new_tokens=model_cfg.thinker_max_new_tokens,
                thinker_do_sample=model_cfg.thinker_do_sample,
                return_audio=model_cfg.return_audio,
                use_audio_in_video=False,
            )

        latency = time.perf_counter() - t0
        logger.info("Generation time: %.2fs", latency)

        # ── Extract sequences and audio from GenerateDecoderOnlyOutput ────────
        # result is a GenerateDecoderOnlyOutput object with .sequences and .audio
        sequences = result.sequences if hasattr(result, 'sequences') else result[0]
        audio_output = None
        
        # Try to get audio from result if it exists
        if hasattr(result, 'audio'):
            audio_output = result.audio
        elif isinstance(result, (tuple, list)) and len(result) > 1:
            audio_output = result[1]
            
        logger.info("sequences shape: %s, audio: %s", sequences.shape, type(audio_output).__name__ if audio_output is not None else 'None')

        # ── Decode text ───────────────────────────────────────────────────────
        # sequences is a tensor of token IDs, decode them to text
        input_len = inputs["input_ids"].shape[1]
        response_text = self.processor.batch_decode(
            sequences[:, input_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()

        logger.info("Response text: %s", response_text)

        # ── Save audio ────────────────────────────────────────────────────────
        saved_path = None
        if model_cfg.return_audio and audio_output is not None:
            if output_path is None:
                ts = int(time.time())
                output_path = self.cfg.audio_output_dir / f"response_{ts}.wav"

            saved_path = save_audio(
                audio_output,
                path=output_path,
                sample_rate=model_cfg.output_sample_rate,
            )

        # ── Release device cache to avoid OOM on repeated calls ──────────────
        if self._device is not None:
            free_device_cache(self._device)

        return {
            "text": response_text,
            "audio_path": saved_path,
            "latency_s": round(latency, 3),
        }

    # ── Context manager support ───────────────────────────────────────────────

    def __enter__(self):
        self.initialize()
        return self

    def __exit__(self, *_):
        self._cleanup()

    def _cleanup(self):
        """Release model from device memory."""
        if self.model is not None:
            del self.model
            self.model = None
        if self._device is not None:
            free_device_cache(self._device)
        self._initialized = False
        logger.info("Pipeline cleaned up.")
