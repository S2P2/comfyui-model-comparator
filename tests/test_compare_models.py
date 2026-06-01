from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "compare_models.py"
spec = importlib.util.spec_from_file_location("compare_models", MODULE_PATH)
compare_models = importlib.util.module_from_spec(spec)
sys.modules["compare_models"] = compare_models
assert spec.loader is not None
spec.loader.exec_module(compare_models)


class CompareModelsTest(unittest.TestCase):
    def test_parse_suite_supports_core_fields_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            suite = Path(tmp) / "suite.jsonl"
            suite.write_text(
                '{"id":"Sign Text","prompt":"A sign that says TEST","tags":["text"],"notes":"note"}\n'
                '{"prompt":"A plain prompt","width":768,"height":512,"seed":7}\n',
                encoding="utf-8",
            )

            prompts = compare_models.parse_suite(suite, 1024, 1024, 42)

        self.assertEqual([p.id for p in prompts], ["sign-text", "p002"])
        self.assertEqual(prompts[0].width, 1024)
        self.assertEqual(prompts[0].height, 1024)
        self.assertEqual(prompts[0].seed, 42)
        self.assertEqual(prompts[0].tags, ("text",))
        self.assertEqual(prompts[1].width, 768)
        self.assertEqual(prompts[1].height, 512)
        self.assertEqual(prompts[1].seed, 7)

    def test_parse_models_preserves_requested_order(self) -> None:
        models = compare_models.parse_models("flux2-dev,z-image-turbo")
        self.assertEqual([m.id for m in models], ["flux2-dev", "z-image-turbo"])

    def test_qwen_2512_lightning_uses_scaled_diffusion_model(self) -> None:
        graph = compare_models.qwen_2512_lightning_prompt("prompt", 1024, 1024, 42, "comparison/run/prompt/model")
        self.assertEqual(
            graph["1"]["inputs"]["unet_name"],
            "qwen_image_2512_fp8_e4m3fn_scaled_comfyui_4steps_v1.0.safetensors",
        )
        self.assertFalse(any(node["class_type"] == "LoraLoaderModelOnly" for node in graph.values()))
        self.assertEqual(graph["8"]["inputs"]["steps"], 4)
        self.assertEqual(graph["8"]["inputs"]["cfg"], 1)

    def test_dry_run_writes_workflows_metadata_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "runs"
            args = argparse.Namespace(
                suite=None,
                prompt="test prompt",
                width=512,
                height=512,
                seed=123,
                host="127.0.0.1",
                port=8188,
                out_dir=out_dir,
                run_dir=None,
                timeout=1,
                dry_run=True,
            )
            prompts = compare_models.prompt_from_args(args.prompt, args.width, args.height, args.seed)
            models = compare_models.parse_models("z-image-turbo,qwen-2512-lightning")

            report = compare_models.run_suite(args, prompts, models)
            run_dir = report.parent
            results = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))

            self.assertTrue(report.exists())
            self.assertTrue((run_dir / "run.json").exists())
            self.assertEqual(len(results), 2)
            self.assertEqual({r["status"] for r in results}, {"dry-run"})
            for result in results:
                self.assertTrue((run_dir / result["workflow"]).exists())


if __name__ == "__main__":
    unittest.main()
