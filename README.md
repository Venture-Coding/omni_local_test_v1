# Qwen2.5-Omni-3B Audio Pipeline

End-to-end audio-in → text-out pipeline using Qwen2.5-Omni-3B on Apple Silicon (M2/M3).

## Quick Start

### 1. Setup Python Environment
```bash
# Clone repo
git clone <repo-url>
cd omni_test_local

# Create venv
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install special transformers build for Qwen2.5-Omni
pip install git+https://github.com/huggingface/transformers@v4.51.3-Qwen2.5-Omni-preview
```

### 2. Download Model Weights (~6GB)
```bash
# From HuggingFace (requires internet)
huggingface-cli download Qwen/Qwen2.5-Omni-3B --local-dir ./models/Qwen2.5-Omni-3B

# OR use the automated script
python scripts/download_model.py
```

### 3. Run the Pipeline

**Text-only response (fast):**
```bash
python main.py audio/input/your_audio.wav --no-audio
```

**With audio output (full pipeline):**
```bash
python main.py audio/input/your_audio.wav
```

**With test tone (no mic needed):**
```bash
python main.py --test-tone
```

## Output

The pipeline returns:
- **Text response**: Model's understanding of the audio input
- **Audio file** (optional): Spoken response saved to `audio/output/response_<timestamp>.wav`
- **Latency**: Wall-clock processing time in seconds

## Smoke Tests

Verify environment setup without downloading model weights:
```bash
python tests/test_pipeline.py
```

Expected: **14/14 tests PASSED**

## Project Structure

```
omni_test_local/
├── src/
│   ├── config.py       # Device profiles & model config
│   ├── pipeline.py     # Core Audio-In → Audio-Out pipeline
│   └── utils.py        # Audio I/O, device utilities
├── scripts/
│   └── download_model.py   # Model weight downloader
├── tests/
│   └── test_pipeline.py    # 14 smoke tests
├── audio/
│   ├── input/          # Place your audio files here
│   └── output/         # Generated responses saved here
├── models/             # Model weights (gitignored, ~11GB)
├── main.py             # CLI entry point
└── requirements.txt    # Pinned dependencies
```

## Key Features

- ✅ **M2/M3 Native**: Uses Apple Silicon MPS for efficient inference
- ✅ **No GPU Required**: Runs on CPU (slower) or MPS (fast)
- ✅ **Low Latency**: ~25-30s per audio (subsequent calls faster)
- ✅ **Battery Friendly**: Optimized for notebook/laptop use
- ✅ **Docker Ready**: Dockerfile included for portability

## Troubleshooting

**Model weights blocked by corporate firewall?**
- Download on personal network (home wifi/mobile hotspot)
- Ask IT to whitelist: `huggingface.co`, `cdn-lfs-us-1.huggingface.co`

**Out of memory errors?**
- Reduce batch size (edit `src/config.py`)
- Use `--no-audio` flag to skip audio generation

**Slow first run?**
- Model load takes 20-30s on first call (cached after)
- This is normal for 6GB+ models on CPU/MPS

## Environment

- Python 3.11.x
- PyTorch 2.4.1 (MPS enabled on Apple Silicon)
- Transformers 4.52.0-dev (Qwen2.5-Omni preview)
- macOS 12+ (M2/M3)

## Notes

- Model weights are NOT committed (11.5GB+)
- All dependencies pinned to avoid breakage
- Tested on: Mac M3 Pro 18GB, Python 3.11.9
- For CUDA/GPU deployment, see `tests/HANDOFF.txt`

## License

Qwen model weights: Alibaba Qwen Research License  
Code: MIT (or as per original repo license)
