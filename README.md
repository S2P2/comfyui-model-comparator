# ComfyUI model comparator

Canonical script: `scripts/compare_models.py`.

The comparator is a decision aid: it runs the same prompt suite through selected ComfyUI models, saves a self-contained run directory, and generates an HTML gallery for side-by-side review.

## Quick start

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --suite comparison-suites/general-text.jsonl
```

Output goes to `comparison-runs/<timestamp>/`:

- `images/` — copied generated PNGs, organized by prompt/model
- `workflows/` — exact ComfyUI API workflow JSON for each image
- `grids/` — one PNG comparison grid per prompt
- `run.json` — run settings, prompt records, model registry metadata
- `results.json` — status/timing/path metadata per prompt/model/seed
- `report.html` — static review gallery with winner + notes export

The script prints a `file://.../report.html` URL when done.

## Prompt suites

Suites are JSONL: one JSON object per line. The starter suite is:

```bash
comparison-suites/general-text.jsonl
```

Supported fields:

```json
{"id":"sign-text","prompt":"...","tags":["text"],"notes":"optional","width":1024,"height":1024,"seed":42}
```

Only `prompt` is required. Defaults come from CLI flags:

- `--width 1024`
- `--height 1024`
- `--seed 42`

Keep the suite square by default; add per-record `width`/`height` only when you intentionally want aspect-ratio coverage.

## Models

List model IDs:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py --list-models
```

Default is all registered models in stable report order:

1. `z-image-turbo`
2. `hidream-o1-dev`
3. `qwen-2512`
4. `qwen-2512-lightning`
5. `flux2-dev`

Limit a run:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --suite comparison-suites/general-text.jsonl \
  --models z-image-turbo,qwen-2512-lightning
```

Each model uses its own known-good default settings; this is not an equal-step benchmark.

## Qwen-Image-2512 Lightning setup

`qwen-2512-lightning` uses the 2512-specific FP8-scaled Lightning diffusion model:

```text
ComfyUI/models/diffusion_models/qwen_image_2512_fp8_e4m3fn_scaled_comfyui_4steps_v1.0.safetensors
```

Source references:

- <https://github.com/ModelTC/Qwen-Image-Lightning>
- <https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning>

The comparator does not auto-download models. Preflight fails with a missing-file list if required files are absent.

## Resume and report rebuilds

Default runs create a new timestamped directory. To resume/append an existing run directory:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --suite comparison-suites/general-text.jsonl \
  --run-dir comparison-runs/20260601-210000
```

Existing images are reused only when the saved workflow hash matches the current prompt/model/seed/size/settings.

Regenerate grids and HTML without calling ComfyUI:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --report-only \
  --run-dir comparison-runs/20260601-210000
```

## One-off prompt

`--suite` is the primary path, but a single prompt is supported:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --prompt 'A cinematic robot holding a sign that says "MODEL TEST"' \
  --models z-image-turbo,hidream-o1-dev
```

## Dry run

Build workflows/metadata/report without contacting ComfyUI:

```bash
ComfyUI/.venv/bin/python scripts/compare_models.py \
  --suite comparison-suites/general-text.jsonl \
  --models z-image-turbo \
  --dry-run
```

## Review export

Open `report.html`, choose a winner per prompt, add notes, then click **Export review JSON**. The export contains decisions plus prompt IDs, model IDs, image paths, timings, and run metadata.
