#!/usr/bin/env python3
"""Compare ComfyUI text-to-image models across prompt suites.

Primary usage:
  ComfyUI/.venv/bin/python scripts/compare_models.py \
    --suite comparison-suites/general-text.jsonl

The runner uses ComfyUI's HTTP API and writes a self-contained run directory under
comparison-runs/ with images, workflows, metadata, per-prompt grids, and report.html.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFont

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8188
DEFAULT_WIDTH = 1024
DEFAULT_HEIGHT = 1024
DEFAULT_SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
COMFYUI_ROOT = REPO_ROOT / "ComfyUI"
DEFAULT_OUT = REPO_ROOT / "comparison-runs"


@dataclass(frozen=True)
class PromptCase:
    id: str
    prompt: str
    width: int
    height: int
    seed: int
    tags: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    settings: dict[str, Any]
    required_files: tuple[str, ...]
    source_urls: tuple[str, ...]
    build: Callable[[str, int, int, int, str], dict[str, Any]]


class ComparatorError(RuntimeError):
    pass


def stable_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(data: Any) -> str:
    return hashlib.sha256(stable_json(data).encode("utf-8")).hexdigest()


def slugify(value: str, fallback: str = "item") -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value or fallback


def relpath(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def http_json(method: str, url: str, payload: dict | None = None, timeout: int = 30) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


def post_prompt(base: str, prompt: dict) -> str:
    client_id = str(uuid.uuid4())
    res = http_json("POST", f"{base}/prompt", {"prompt": prompt, "client_id": client_id}, timeout=120)
    return res["prompt_id"]


def wait_for_history(base: str, prompt_id: str, timeout: int) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        hist = http_json("GET", f"{base}/history/{prompt_id}", timeout=30)
        if prompt_id in hist:
            item = hist[prompt_id]
            status = item.get("status", {})
            messages = status.get("messages", [])
            if any(m[0] == "execution_error" for m in messages if isinstance(m, list) and m):
                raise RuntimeError(json.dumps(status, indent=2))
            if status.get("completed"):
                return item
        time.sleep(1)
    raise TimeoutError(f"Timed out waiting for {prompt_id}")


def free_memory(base: str) -> None:
    try:
        http_json("POST", f"{base}/free", {"unload_models": True, "free_memory": True}, timeout=30)
    except Exception:
        pass


def download_first_image(base: str, history_item: dict, target: Path) -> Path:
    outputs = history_item.get("outputs", {})
    for node_out in outputs.values():
        for image in node_out.get("images", []):
            params = urllib.parse.urlencode({
                "filename": image["filename"],
                "subfolder": image.get("subfolder", ""),
                "type": image.get("type", "output"),
            })
            url = f"{base}/view?{params}"
            target.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, target)
            return target
    raise RuntimeError("No image output found")


def z_image_prompt(prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "z_image_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_4b.safetensors", "type": "lumina2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3, "model": ["1", 0]}},
        "8": {"class_type": "KSampler", "inputs": {
            "seed": seed, "steps": 8, "cfg": 1, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1,
            "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]
        }},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["9", 0]}},
    }


def hidream_prompt(prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "hidream_o1_image_dev_bf16.safetensors"}},
        "2": {"class_type": "ModelNoiseScale", "inputs": {"noise_scale": 7.6, "model": ["1", 0]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "5": {"class_type": "EmptyHiDreamO1LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "6": {"class_type": "BasicScheduler", "inputs": {"scheduler": "normal", "steps": 28, "denoise": 1, "model": ["2", 0]}},
        "7": {"class_type": "SamplerLCM", "inputs": {"s_noise": 1, "s_noise_end": 1, "noise_clip_std": 2.5}},
        "8": {"class_type": "SamplerCustom", "inputs": {
            "add_noise": True, "noise_seed": seed, "cfg": 1, "model": ["2", 0], "positive": ["3", 0], "negative": ["4", 0],
            "sampler": ["7", 0], "sigmas": ["6", 0], "latent_image": ["5", 0]
        }},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]}},
        "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["9", 0]}},
    }


def qwen_2512_prompt(prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return qwen_2512_graph(prompt, width, height, seed, prefix, lightning=False)


def qwen_2512_lightning_prompt(prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return qwen_2512_graph(prompt, width, height, seed, prefix, lightning=True)


def qwen_2512_graph(prompt: str, width: int, height: int, seed: int, prefix: str, lightning: bool) -> dict:
    graph: dict[str, Any] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2512_fp8_e4m3fn.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_2.5_vl_7b_fp8_scaled.safetensors", "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptySD3LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
    }
    if lightning:
        graph["1"]["inputs"]["unet_name"] = "qwen_image_2512_fp8_e4m3fn_scaled_comfyui_4steps_v1.0.safetensors"
        graph.update({
            "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3.0, "model": ["1", 0]}},
            "8": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": 4, "cfg": 1, "sampler_name": "euler", "scheduler": "simple", "denoise": 1,
                "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]
            }},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
            "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["9", 0]}},
        })
    else:
        graph.update({
            "7": {"class_type": "ModelSamplingAuraFlow", "inputs": {"shift": 3.0, "model": ["1", 0]}},
            "8": {"class_type": "KSampler", "inputs": {
                "seed": seed, "steps": 20, "cfg": 4, "sampler_name": "euler", "scheduler": "simple", "denoise": 1,
                "model": ["7", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]
            }},
            "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
            "10": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["9", 0]}},
        })
    return graph


def flux2_dev_prompt(prompt: str, width: int, height: int, seed: int, prefix: str) -> dict:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "flux2_dev_fp8mixed.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "mistral_3_small_flux2_fp8.safetensors", "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "flux2-vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "FluxGuidance", "inputs": {"guidance": 4, "conditioning": ["4", 0]}},
        "6": {"class_type": "BasicGuider", "inputs": {"model": ["1", 0], "conditioning": ["5", 0]}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "8": {"class_type": "Flux2Scheduler", "inputs": {"width": width, "height": height, "steps": 20}},
        "9": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {"noise": ["10", 0], "guider": ["6", 0], "sampler": ["7", 0], "sigmas": ["8", 0], "latent_image": ["9", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["12", 0]}},
    }


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "z-image-turbo": ModelSpec(
        id="z-image-turbo",
        label="Z-Image-Turbo BF16",
        settings={"steps": 8, "cfg": 1, "sampler": "res_multistep", "scheduler": "simple"},
        required_files=("models/diffusion_models/z_image_turbo_bf16.safetensors", "models/text_encoders/qwen_3_4b.safetensors", "models/vae/ae.safetensors"),
        source_urls=("https://huggingface.co/Comfy-Org/Z-Image_ComfyUI",),
        build=z_image_prompt,
    ),
    "hidream-o1-dev": ModelSpec(
        id="hidream-o1-dev",
        label="HiDream-O1 Dev BF16",
        settings={"steps": 28, "cfg": 1, "sampler": "SamplerLCM", "scheduler": "normal", "noise_scale": 7.6},
        required_files=("models/checkpoints/hidream_o1_image_dev_bf16.safetensors", "models/text_encoders/gemma4_e4b_it_fp8_scaled.safetensors"),
        source_urls=("https://huggingface.co/Comfy-Org/HiDream-O1_ComfyUI",),
        build=hidream_prompt,
    ),
    "qwen-2512": ModelSpec(
        id="qwen-2512",
        label="Qwen-Image-2512 FP8",
        settings={"steps": 20, "cfg": 4, "sampler": "euler", "scheduler": "simple"},
        required_files=("models/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors", "models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "models/vae/qwen_image_vae.safetensors"),
        source_urls=("https://docs.comfy.org/tutorials/image/qwen/qwen-image-2512",),
        build=qwen_2512_prompt,
    ),
    "qwen-2512-lightning": ModelSpec(
        id="qwen-2512-lightning",
        label="Qwen-Image-2512 Lightning FP8",
        settings={"steps": 4, "cfg": 1, "sampler": "euler", "scheduler": "simple"},
        required_files=("models/diffusion_models/qwen_image_2512_fp8_e4m3fn_scaled_comfyui_4steps_v1.0.safetensors", "models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", "models/vae/qwen_image_vae.safetensors"),
        source_urls=("https://github.com/ModelTC/Qwen-Image-Lightning", "https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning"),
        build=qwen_2512_lightning_prompt,
    ),
    "flux2-dev": ModelSpec(
        id="flux2-dev",
        label="FLUX.2-dev FP8 mixed",
        settings={"steps": 20, "guidance": 4, "sampler": "euler", "scheduler": "Flux2Scheduler"},
        required_files=("models/diffusion_models/flux2_dev_fp8mixed.safetensors", "models/text_encoders/mistral_3_small_flux2_fp8.safetensors", "models/vae/flux2-vae.safetensors"),
        source_urls=("https://huggingface.co/Comfy-Org/FLUX.2-dev_ComfyUI",),
        build=flux2_dev_prompt,
    ),
}


def parse_suite(path: Path, default_width: int, default_height: int, default_seed: int) -> list[PromptCase]:
    prompts: list[PromptCase] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ComparatorError(f"{path}:{line_no}: invalid JSONL: {exc}") from exc
            if isinstance(item, str):
                record = {"prompt": item}
            elif isinstance(item, dict):
                record = item
            else:
                raise ComparatorError(f"{path}:{line_no}: expected object or string")
            prompt = str(record.get("prompt", "")).strip()
            if not prompt:
                raise ComparatorError(f"{path}:{line_no}: missing prompt")
            raw_id = str(record.get("id") or f"p{line_no:03d}")
            prompt_id = slugify(raw_id, fallback=f"p{line_no:03d}")
            if prompt_id in seen:
                raise ComparatorError(f"{path}:{line_no}: duplicate prompt id {prompt_id!r}")
            seen.add(prompt_id)
            tags_raw = record.get("tags", [])
            if isinstance(tags_raw, str):
                tags = tuple(t.strip() for t in tags_raw.split(",") if t.strip())
            elif isinstance(tags_raw, list):
                tags = tuple(str(t) for t in tags_raw)
            else:
                raise ComparatorError(f"{path}:{line_no}: tags must be a string or list")
            prompts.append(PromptCase(
                id=prompt_id,
                prompt=prompt,
                width=int(record.get("width", default_width)),
                height=int(record.get("height", default_height)),
                seed=int(record.get("seed", default_seed)),
                tags=tags,
                notes=str(record.get("notes", "")),
            ))
    if not prompts:
        raise ComparatorError(f"{path}: no prompts found")
    return prompts


def prompt_from_args(prompt: str, width: int, height: int, seed: int) -> list[PromptCase]:
    return [PromptCase(id="prompt", prompt=prompt, width=width, height=height, seed=seed)]


def parse_models(value: str | None) -> list[ModelSpec]:
    if not value:
        return list(MODEL_REGISTRY.values())
    ids = [part.strip() for part in value.split(",") if part.strip()]
    if not ids:
        raise ComparatorError("--models was provided but no model ids were parsed")
    unknown = [model_id for model_id in ids if model_id not in MODEL_REGISTRY]
    if unknown:
        valid = ", ".join(MODEL_REGISTRY)
        raise ComparatorError(f"Unknown model id(s): {', '.join(unknown)}. Valid ids: {valid}")
    return [MODEL_REGISTRY[model_id] for model_id in ids]


def check_required_files(models: list[ModelSpec], comfyui_root: Path = COMFYUI_ROOT) -> None:
    missing: list[str] = []
    for model in models:
        for rel in model.required_files:
            path = comfyui_root / rel
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(f"{model.id}: {rel}")
    if missing:
        raise ComparatorError("Missing required model files:\n" + "\n".join(f"  - {m}" for m in missing))


def check_server(base: str) -> None:
    try:
        http_json("GET", f"{base}/system_stats", timeout=10)
    except Exception as exc:
        raise ComparatorError(f"ComfyUI server is not reachable at {base}: {exc}") from exc


def build_workflow(model: ModelSpec, prompt_case: PromptCase, run_id: str) -> dict[str, Any]:
    prefix = f"comparison/{run_id}/{prompt_case.id}/{model.id}"
    return model.build(prompt_case.prompt, prompt_case.width, prompt_case.height, prompt_case.seed, prefix)


def result_key(prompt_id: str, model_id: str, seed: int) -> str:
    return f"{prompt_id}|{model_id}|{seed}"


def load_results(run_dir: Path) -> dict[str, dict[str, Any]]:
    path = run_dir / "results.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return {r["key"]: r for r in data if isinstance(r, dict) and "key" in r}
    if isinstance(data, dict):
        return data
    return {}


def save_results(run_dir: Path, results: dict[str, dict[str, Any]]) -> None:
    path = run_dir / "results.json"
    ordered = [results[k] for k in sorted(results)]
    path.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")


def make_run_metadata(run_id: str, args: argparse.Namespace, prompts: list[PromptCase], models: list[ModelSpec]) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "suite": str(args.suite) if args.suite else None,
        "prompt_arg": args.prompt,
        "defaults": {"width": args.width, "height": args.height, "seed": args.seed},
        "execution": {"order": "model-major", "free_memory_between_models": True, "timing": "wall-clock queue time"},
        "prompts": [p.__dict__ | {"tags": list(p.tags)} for p in prompts],
        "models": [{"id": m.id, "label": m.label, "settings": m.settings, "required_files": list(m.required_files), "source_urls": list(m.source_urls)} for m in models],
    }


def expected_paths(run_dir: Path, prompt_case: PromptCase, model: ModelSpec) -> tuple[Path, Path]:
    image_path = run_dir / "images" / prompt_case.id / f"{model.id}-seed{prompt_case.seed}.png"
    workflow_path = run_dir / "workflows" / prompt_case.id / f"{model.id}-seed{prompt_case.seed}.json"
    return image_path, workflow_path


def existing_result_is_valid(result: dict[str, Any] | None, run_dir: Path, workflow_hash: str, image_path: Path) -> bool:
    if not result:
        return False
    if result.get("status") != "success":
        return False
    if result.get("workflow_hash") != workflow_hash:
        return False
    rel_image = result.get("image")
    if rel_image != relpath(image_path, run_dir):
        return False
    return image_path.is_file() and image_path.stat().st_size > 0


def run_generation(base: str, model: ModelSpec, prompt_case: PromptCase, workflow: dict[str, Any], image_path: Path, timeout: int) -> tuple[Path, float]:
    start = time.time()
    prompt_id = post_prompt(base, workflow)
    print(f"queued {model.id} / {prompt_case.id}: {prompt_id}")
    hist = wait_for_history(base, prompt_id, timeout)
    elapsed = time.time() - start
    path = download_first_image(base, hist, image_path)
    print(f"done {model.id} / {prompt_case.id}: {elapsed:.1f}s -> {path}")
    return path, elapsed


def record_for_success(run_dir: Path, prompt_case: PromptCase, model: ModelSpec, image_path: Path, workflow_path: Path, workflow_hash: str, elapsed: float | None, reused: bool) -> dict[str, Any]:
    return {
        "key": result_key(prompt_case.id, model.id, prompt_case.seed),
        "status": "success",
        "prompt_id": prompt_case.id,
        "model_id": model.id,
        "seed": prompt_case.seed,
        "width": prompt_case.width,
        "height": prompt_case.height,
        "image": relpath(image_path, run_dir),
        "workflow": relpath(workflow_path, run_dir),
        "workflow_hash": workflow_hash,
        "elapsed_seconds": elapsed,
        "reused": reused,
        "settings": model.settings,
    }


def record_for_error(run_dir: Path, prompt_case: PromptCase, model: ModelSpec, workflow_path: Path, workflow_hash: str, error: BaseException) -> dict[str, Any]:
    return {
        "key": result_key(prompt_case.id, model.id, prompt_case.seed),
        "status": "error",
        "prompt_id": prompt_case.id,
        "model_id": model.id,
        "seed": prompt_case.seed,
        "width": prompt_case.width,
        "height": prompt_case.height,
        "workflow": relpath(workflow_path, run_dir),
        "workflow_hash": workflow_hash,
        "error": f"{type(error).__name__}: {error}",
        "traceback": traceback.format_exc(),
        "settings": model.settings,
    }


def create_grid_for_prompt(run_dir: Path, prompt_case: PromptCase, models: list[ModelSpec], results: dict[str, dict[str, Any]]) -> Path | None:
    cells: list[tuple[str, Path | None, float | None, str]] = []
    for model in models:
        result = results.get(result_key(prompt_case.id, model.id, prompt_case.seed))
        if result and result.get("status") == "success" and result.get("image"):
            cells.append((model.label, run_dir / result["image"], result.get("elapsed_seconds"), "success"))
        elif result:
            cells.append((model.label, None, None, result.get("error", "error")))
        else:
            cells.append((model.label, None, None, "missing"))
    if not cells:
        return None

    thumb_w = min(prompt_case.width, 512)
    thumb_h = min(prompt_case.height, 512)
    title_h = 80
    footer_h = 150
    pad = 18
    canvas_w = len(cells) * thumb_w + (len(cells) + 1) * pad
    canvas_h = thumb_h + title_h + footer_h + 3 * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#101522")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, (label, image_path, elapsed, status) in enumerate(cells):
        x = pad + i * (thumb_w + pad)
        y = title_h + pad
        timing = "" if elapsed is None else f" ({elapsed:.1f}s)"
        draw.text((x, 16), f"{label}{timing}", fill="white", font=font)
        if image_path and image_path.exists():
            with Image.open(image_path) as img:
                img = img.convert("RGB")
                img.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
                canvas.paste(img, (x, y))
        else:
            draw.rectangle((x, y, x + thumb_w - 1, y + thumb_h - 1), outline="#526078", fill="#1a2233")
            draw.multiline_text((x + 12, y + 12), status[:200], fill="#ffb4b4", font=font, spacing=4)
    footer = f"{prompt_case.id}\nPrompt: {prompt_case.prompt}\nResolution: {prompt_case.width}x{prompt_case.height} | Seed: {prompt_case.seed}"
    draw.multiline_text((pad, thumb_h + title_h + 2 * pad), footer, fill="#d5ddf0", font=font, spacing=4)
    grid_path = run_dir / "grids" / f"{prompt_case.id}.png"
    grid_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(grid_path)
    return grid_path


def generate_grids(run_dir: Path, prompts: list[PromptCase], models: list[ModelSpec], results: dict[str, dict[str, Any]]) -> list[str]:
    grid_paths: list[str] = []
    for prompt_case in prompts:
        grid = create_grid_for_prompt(run_dir, prompt_case, models, results)
        if grid:
            grid_paths.append(relpath(grid, run_dir))
    return grid_paths


def render_report(run_dir: Path) -> Path:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    results = load_results(run_dir)
    prompts = run["prompts"]
    models = run["models"]

    successes = [r for r in results.values() if r.get("status") == "success"]
    failures = [r for r in results.values() if r.get("status") == "error"]
    by_model: dict[str, list[dict[str, Any]]] = {m["id"]: [] for m in models}
    for result in results.values():
        by_model.setdefault(result.get("model_id", ""), []).append(result)

    summary_rows = []
    for model in models:
        rows = by_model.get(model["id"], [])
        ok = [r for r in rows if r.get("status") == "success"]
        times = [r.get("elapsed_seconds") for r in ok if isinstance(r.get("elapsed_seconds"), (int, float))]
        avg = sum(times) / len(times) if times else None
        summary_rows.append((model["label"], len(ok), len([r for r in rows if r.get("status") == "error"]), avg))

    report_data = {"run": run, "results": list(results.values())}
    data_json = json.dumps(report_data, ensure_ascii=False).replace("</", "<\\/")

    css = """
    :root { color-scheme: dark; --bg:#0d1117; --panel:#151b23; --muted:#8b949e; --text:#e6edf3; --line:#30363d; --accent:#58a6ff; --bad:#ff7b72; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background:var(--bg); color:var(--text); }
    header { position:sticky; top:0; z-index:2; background:rgba(13,17,23,.95); border-bottom:1px solid var(--line); padding:16px 22px; }
    h1 { margin:0 0 8px; font-size:22px; }
    a { color:var(--accent); }
    .muted { color:var(--muted); }
    .summary { display:flex; gap:16px; flex-wrap:wrap; margin-top:10px; }
    .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 12px; }
    main { padding:20px; }
    table.gallery { border-collapse:separate; border-spacing:0; width:100%; table-layout:fixed; }
    th, td { border-bottom:1px solid var(--line); border-right:1px solid var(--line); vertical-align:top; padding:10px; }
    th:first-child, td:first-child { border-left:1px solid var(--line); }
    thead th { position:sticky; top:94px; background:#111820; z-index:1; border-top:1px solid var(--line); }
    .prompt { width:260px; }
    img.thumb { width:100%; height:auto; border-radius:8px; background:#222; }
    .cell-meta { font-size:12px; color:var(--muted); margin-top:6px; }
    .error { color:var(--bad); white-space:pre-wrap; font-size:12px; }
    .review { margin-top:10px; display:grid; gap:8px; }
    textarea { width:100%; min-height:58px; resize:vertical; box-sizing:border-box; border-radius:8px; border:1px solid var(--line); background:#0d1117; color:var(--text); padding:8px; }
    select, button { border-radius:8px; border:1px solid var(--line); background:#21262d; color:var(--text); padding:7px 9px; }
    button { cursor:pointer; }
    .tag { display:inline-block; border:1px solid var(--line); color:var(--muted); border-radius:999px; padding:1px 7px; margin:2px; font-size:12px; }
    .grid-link { margin-top:8px; font-size:12px; }
    """

    parts: list[str] = []
    parts.append("<!doctype html><html><head><meta charset='utf-8'><title>ComfyUI Comparator</title>")
    parts.append(f"<style>{css}</style></head><body>")
    parts.append("<header>")
    parts.append(f"<h1>ComfyUI Comparator: {html.escape(run['run_id'])}</h1>")
    parts.append(f"<div class='muted'>{len(prompts)} prompts × {len(models)} models · {len(successes)} successes · {len(failures)} failures · timing is wall-clock queue time</div>")
    parts.append("<div class='summary'>")
    for label, ok_count, fail_count, avg in summary_rows:
        avg_text = "n/a" if avg is None else f"{avg:.1f}s avg"
        parts.append(f"<div class='card'><strong>{html.escape(label)}</strong><br>{ok_count} ok · {fail_count} fail · {avg_text}<br><span class='winner-count' data-model='{html.escape(label)}'>0 wins</span></div>")
    parts.append("<div class='card'><button id='export'>Export review JSON</button><br><span class='muted'>Winner + notes are stored in this browser and exportable.</span></div>")
    parts.append("</div></header><main>")
    parts.append("<table class='gallery'><thead><tr><th class='prompt'>Prompt</th>")
    for model in models:
        parts.append(f"<th>{html.escape(model['label'])}<br><span class='muted'>{html.escape(model['id'])}</span></th>")
    parts.append("</tr></thead><tbody>")

    for prompt in prompts:
        prompt_id = prompt["id"]
        parts.append(f"<tr data-prompt='{html.escape(prompt_id)}'><td class='prompt'>")
        parts.append(f"<strong>{html.escape(prompt_id)}</strong><p>{html.escape(prompt['prompt'])}</p>")
        parts.append(f"<div class='muted'>{prompt['width']}×{prompt['height']} · seed {prompt['seed']}</div>")
        for tag in prompt.get("tags", []):
            parts.append(f"<span class='tag'>{html.escape(tag)}</span>")
        grid = Path("grids") / f"{prompt_id}.png"
        if (run_dir / grid).exists():
            parts.append(f"<div class='grid-link'><a href='{html.escape(grid.as_posix())}'>prompt grid</a></div>")
        parts.append("<div class='review'><label>Winner<br><select class='winner'>")
        parts.append("<option value=''>— choose —</option>")
        for model in models:
            parts.append(f"<option value='{html.escape(model['id'])}'>{html.escape(model['label'])}</option>")
        parts.append("</select></label><label>Notes<br><textarea class='notes' placeholder='Why did this win? Failures? Text quality?'></textarea></label></div>")
        parts.append("</td>")
        for model in models:
            key = result_key(prompt_id, model["id"], int(prompt["seed"]))
            result = results.get(key)
            parts.append("<td>")
            if result and result.get("status") == "success":
                image = result.get("image")
                parts.append(f"<a href='{html.escape(image)}'><img class='thumb' src='{html.escape(image)}' loading='lazy'></a>")
                elapsed = result.get("elapsed_seconds")
                elapsed_text = "reused" if elapsed is None else f"{elapsed:.1f}s"
                parts.append(f"<div class='cell-meta'>{elapsed_text} · <a href='{html.escape(result.get('workflow', ''))}'>workflow</a></div>")
            elif result and result.get("status") == "error":
                parts.append(f"<div class='error'>{html.escape(result.get('error', 'error'))}</div>")
                workflow = result.get("workflow")
                if workflow:
                    parts.append(f"<div class='cell-meta'><a href='{html.escape(workflow)}'>workflow</a></div>")
            elif result:
                workflow = result.get("workflow", "")
                parts.append(f"<div class='muted'>{html.escape(result.get('status', 'unknown'))}</div>")
                if workflow:
                    parts.append(f"<div class='cell-meta'><a href='{html.escape(workflow)}'>workflow</a></div>")
            else:
                parts.append("<div class='muted'>missing</div>")
            parts.append("</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></main>")

    js = f"""
    const reportData = {data_json};
    const storageKey = 'comfyui-comparator-review-' + reportData.run.run_id;
    function collectReview() {{
      const prompts = {{}};
      document.querySelectorAll('tr[data-prompt]').forEach(row => {{
        const id = row.dataset.prompt;
        prompts[id] = {{ winner: row.querySelector('.winner').value, notes: row.querySelector('.notes').value }};
      }});
      return {{ run_id: reportData.run.run_id, exported_at: new Date().toISOString(), prompts, context: reportData }};
    }}
    function saveReview() {{
      localStorage.setItem(storageKey, JSON.stringify(collectReview()));
      updateWinnerCounts();
    }}
    function loadReview() {{
      const raw = localStorage.getItem(storageKey);
      if (!raw) return;
      const data = JSON.parse(raw);
      Object.entries(data.prompts || {{}}).forEach(([id, review]) => {{
        const row = document.querySelector(`tr[data-prompt="${{CSS.escape(id)}}"]`);
        if (!row) return;
        row.querySelector('.winner').value = review.winner || '';
        row.querySelector('.notes').value = review.notes || '';
      }});
      updateWinnerCounts();
    }}
    function updateWinnerCounts() {{
      const counts = {{}};
      document.querySelectorAll('.winner').forEach(sel => {{ if (sel.value) counts[sel.value] = (counts[sel.value] || 0) + 1; }});
      document.querySelectorAll('.winner-count').forEach(el => {{
        const label = el.dataset.model;
        const model = reportData.run.models.find(m => m.label === label);
        const count = model ? (counts[model.id] || 0) : 0;
        el.textContent = count + (count === 1 ? ' win' : ' wins');
      }});
    }}
    document.querySelectorAll('.winner,.notes').forEach(el => el.addEventListener('input', saveReview));
    document.getElementById('export').addEventListener('click', () => {{
      const blob = new Blob([JSON.stringify(collectReview(), null, 2)], {{type:'application/json'}});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = reportData.run.run_id + '-review.json';
      a.click();
      URL.revokeObjectURL(url);
    }});
    loadReview();
    """
    parts.append(f"<script>{js}</script></body></html>")

    report_path = run_dir / "report.html"
    report_path.write_text("".join(parts), encoding="utf-8")
    return report_path


def run_suite(args: argparse.Namespace, prompts: list[PromptCase], models: list[ModelSpec]) -> Path:
    base = f"http://{args.host}:{args.port}"
    run_dir = args.run_dir if args.run_dir else args.out_dir / time.strftime("%Y%m%d-%H%M%S")
    run_dir = run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name

    run_meta = make_run_metadata(run_id, args, prompts, models)
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    results = load_results(run_dir)

    if args.dry_run:
        for model in models:
            for prompt_case in prompts:
                workflow = build_workflow(model, prompt_case, run_id)
                image_path, workflow_path = expected_paths(run_dir, prompt_case, model)
                workflow_path.parent.mkdir(parents=True, exist_ok=True)
                workflow_path.write_text(json.dumps(workflow, indent=2, ensure_ascii=False), encoding="utf-8")
                key = result_key(prompt_case.id, model.id, prompt_case.seed)
                results[key] = {
                    "key": key,
                    "status": "dry-run",
                    "prompt_id": prompt_case.id,
                    "model_id": model.id,
                    "seed": prompt_case.seed,
                    "width": prompt_case.width,
                    "height": prompt_case.height,
                    "workflow": relpath(workflow_path, run_dir),
                    "workflow_hash": sha256_json(workflow),
                    "settings": model.settings,
                }
        save_results(run_dir, results)
        report_path = render_report(run_dir)
        return report_path

    for model in models:
        free_memory(base)
        for prompt_case in prompts:
            workflow = build_workflow(model, prompt_case, run_id)
            workflow_hash = sha256_json(workflow)
            image_path, workflow_path = expected_paths(run_dir, prompt_case, model)
            workflow_path.parent.mkdir(parents=True, exist_ok=True)
            workflow_path.write_text(json.dumps(workflow, indent=2, ensure_ascii=False), encoding="utf-8")
            key = result_key(prompt_case.id, model.id, prompt_case.seed)
            if existing_result_is_valid(results.get(key), run_dir, workflow_hash, image_path):
                print(f"reuse {model.id} / {prompt_case.id}: {image_path}")
                old = dict(results[key])
                old["reused"] = True
                results[key] = old
                save_results(run_dir, results)
                continue
            try:
                path, elapsed = run_generation(base, model, prompt_case, workflow, image_path, args.timeout)
                results[key] = record_for_success(run_dir, prompt_case, model, path, workflow_path, workflow_hash, elapsed, reused=False)
            except Exception as exc:
                print(f"ERROR {model.id} / {prompt_case.id}: {exc}", file=sys.stderr)
                results[key] = record_for_error(run_dir, prompt_case, model, workflow_path, workflow_hash, exc)
            save_results(run_dir, results)
        free_memory(base)

    grids = generate_grids(run_dir, prompts, models, results)
    run_meta["grids"] = grids
    (run_dir / "run.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    report_path = render_report(run_dir)
    return report_path


def load_run_context(run_dir: Path) -> tuple[list[PromptCase], list[ModelSpec]]:
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    prompts = [PromptCase(id=p["id"], prompt=p["prompt"], width=int(p["width"]), height=int(p["height"]), seed=int(p["seed"]), tags=tuple(p.get("tags", [])), notes=p.get("notes", "")) for p in run["prompts"]]
    models = [MODEL_REGISTRY[m["id"]] for m in run["models"] if m["id"] in MODEL_REGISTRY]
    return prompts, models


def report_only(run_dir: Path) -> Path:
    prompts, models = load_run_context(run_dir)
    results = load_results(run_dir)
    grids = generate_grids(run_dir, prompts, models, results)
    run_path = run_dir / "run.json"
    run_meta = json.loads(run_path.read_text(encoding="utf-8"))
    run_meta["grids"] = grids
    run_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return render_report(run_dir)


def list_models() -> None:
    for model in MODEL_REGISTRY.values():
        settings = ", ".join(f"{k}={v}" for k, v in model.settings.items())
        print(f"{model.id}\t{model.label}\t{settings}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run ComfyUI model comparisons across prompt suites.")
    ap.add_argument("--suite", type=Path, help="JSONL prompt suite. Each line: {id,prompt,tags,notes,width,height,seed}.")
    ap.add_argument("--prompt", help="One-off prompt convenience path when no --suite is provided.")
    ap.add_argument("--models", help="Comma-separated model ids. Defaults to all registry models in report order.")
    ap.add_argument("--list-models", action="store_true", help="List available model ids and exit.")
    ap.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    ap.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--run-dir", type=Path, help="Existing run dir to resume/append, or explicit new run dir.")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true", help="Build workflows and metadata without contacting ComfyUI.")
    ap.add_argument("--report-only", action="store_true", help="Regenerate grids/report.html from an existing --run-dir without generation.")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.list_models:
            list_models()
            return 0
        if args.report_only:
            if not args.run_dir:
                raise ComparatorError("--report-only requires --run-dir")
            report_path = report_only(args.run_dir.resolve())
            print(f"report: {report_path}")
            print(f"file://{report_path}")
            return 0
        models = parse_models(args.models)
        if args.suite and args.prompt:
            raise ComparatorError("Use either --suite or --prompt, not both")
        if args.suite:
            prompts = parse_suite(args.suite, args.width, args.height, args.seed)
        elif args.prompt:
            prompts = prompt_from_args(args.prompt, args.width, args.height, args.seed)
        else:
            raise ComparatorError("Provide --suite or --prompt, or use --list-models")
        check_required_files(models)
        if not args.dry_run:
            check_server(f"http://{args.host}:{args.port}")
        report_path = run_suite(args, prompts, models)
        print(f"report: {report_path}")
        print(f"file://{report_path}")
        return 0
    except ComparatorError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
