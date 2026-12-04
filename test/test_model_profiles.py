"""Collect static model profiles without loading the models."""

import argparse
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from toolbar import config
from toolbar.profiler import (
    json_size_bytes,
    payload_size_bytes,
    update_model_profiles,
)

from toolbar.model_profiles import (
    collect_profiles,
    ncnn_profile,
    qwen_profile,
    ollama_profile,
)
from toolbar.payload_totals import measure_static_payload


class ModelProfileTests(unittest.TestCase):
    def test_payloads(self):
        class Tensor:
            def numel(self):
                return 3

            def element_size(self):
                return 4

        self.assertEqual(payload_size_bytes("猫"), 3)
        self.assertEqual(json_size_bytes({"猫": [1]}), 11)
        self.assertEqual(payload_size_bytes(b"abcd"), 4)
        self.assertEqual(payload_size_bytes(memoryview(b"abcd").cast("H")), 4)
        self.assertEqual(payload_size_bytes(Tensor()), 12)
        self.assertIsNone(payload_size_bytes(None))
        with TemporaryDirectory() as temporary:
            image = Path(temporary) / "image.ppm"
            image.write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")
            self.assertEqual(payload_size_bytes(image), 14)

    def test_ncnn_and_gguf_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.ncnn.bin").write_bytes(b"1234")
            self.assertIsNone(ncnn_profile("YOLO11n", root)["total_model_size_bytes"])
            (root / "model.ncnn.param").write_bytes(b"12")
            (root / "metadata.yaml").write_bytes(b"123")
            (root / "unrelated.bin").write_bytes(b"ignored")
            profile = ncnn_profile("YOLO11n", root)
            self.assertEqual(profile["weight_size_bytes"], 4)
            self.assertEqual(profile["total_model_size_bytes"], 9)

            gguf = root / "model.gguf"
            self.assertIsNone(qwen_profile(gguf)["weight_size_bytes"])
            gguf.write_bytes(b"12345")
            # The fixture is not a valid GGUF model.
            with patch("gguf.GGUFReader", side_effect=ValueError("Invalid test GGUF")):
                self.assertEqual(qwen_profile(gguf)["total_model_size_bytes"], 5)

    def test_ollama_counts_unique_blobs_for_selected_tag(self):
        with TemporaryDirectory() as temporary:
            store = Path(temporary)
            (store / "blobs").mkdir()
            settings = b'{"model_format":"gguf","file_type":"Q8_0"}'
            entries = []
            for key, data, media_type in (
                ("a", settings, "application/vnd.docker.container.image.v1+json"),
                ("b", b"weights", "application/vnd.ollama.image.model"),
                ("c", b"projector", "application/vnd.ollama.image.projector"),
                ("d", b"template", "application/vnd.ollama.image.template"),
            ):
                digest = key * 64
                (store / "blobs" / f"sha256-{digest}").write_bytes(data)
                entries.append({"digest": f"sha256:{digest}", "mediaType": media_type})

            model = "example/smolvlm:q8_0"
            manifest = store / "manifests/registry.ollama.ai/example/smolvlm/q8_0"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps({"config": entries[0], "layers": entries[1:] + [entries[1]]}),
                encoding="utf-8",
            )
            (store / "blobs" / ("sha256-" + "e" * 64)).write_bytes(b"unused")
            profile = ollama_profile(store, model)
            self.assertEqual(profile["model_format"], "GGUF")
            self.assertIsNone(profile["precision"])
            self.assertEqual(profile["weight_size_bytes"], 16)
            self.assertEqual(
                profile["total_model_size_bytes"],
                manifest.stat().st_size + len(settings) + 16 + len(b"template"),
            )
            self.assertIsNone(ollama_profile(store, "example/smolvlm")["weight_size_bytes"])

            (store / "blobs" / ("sha256-" + "d" * 64)).unlink()
            profile = ollama_profile(store, model)
            self.assertEqual(profile["weight_size_bytes"], 16)
            self.assertIsNone(profile["total_model_size_bytes"])

            (store / "blobs" / ("sha256-" + "c" * 64)).unlink()
            profile = ollama_profile(store, model)
            self.assertIsNone(profile["weight_size_bytes"])

    def test_model_registry_and_history(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "model_profiles.json"
            history = {"pipeline_runs": [{"id": 1}], "stage_profiles": [{"id": 2}]}
            output.write_text(json.dumps(history), encoding="utf-8")

            with (
                patch.object(config, "ROOT", root),
                patch.object(config, "OUTPUT_DIR", root),
                patch.object(config, "YOLO_MODEL", root / "yolo11n_ncnn_model"),
                patch.dict(os.environ, {"DEEPSEEK_MODEL": "deepseek-flash"}),
                patch("sys.argv", ["test_model_profiles.py", "--ollama-models", str(root)]),
            ):
                main()

            saved = json.loads(output.read_text(encoding="utf-8"))
            models = saved["models"]

            for model in config.VLM_COMPARISON_MODELS:
                self.assertEqual(models[model]["model_id"], model)
                self.assertFalse(models[model]["is_alias"])
                self.assertIsNone(models[model]["static_payload_bytes"])

            self.assertTrue(models["SmolVLM"]["is_alias"])
            self.assertEqual(models["SmolVLM"]["alias_of"], config.VLM_MODEL)
            self.assertIsNone(models["deepseek-flash"]["static_payload_bytes"])

            for key, records in history.items():
                self.assertEqual(saved[key], records)

    def test_static_payload_model_identity(self):
        first, second, missing = config.VLM_COMPARISON_MODELS[1:4]

        profiles = {
            first: {"total_model_size_bytes": 100},
            second: {"total_model_size_bytes": 200},
            missing: {"total_model_size_bytes": None},
            "SmolVLM": {"total_model_size_bytes": 999},
        }

        stages = [
            {"stage": "smolvlm_inference", "model": model}
            for model in (first, second, second)
        ]

        self.assertEqual(
            measure_static_payload(stages, profiles),
            (300, {first: 100, second: 200}),
        )

        self.assertEqual(
            measure_static_payload(
                [{"stage": "smolvlm_inference", "model": missing}],
                profiles,
            ),
            (None, {missing: None}),
        )

        self.assertEqual(
            measure_static_payload(
                [{"stage": "smolvlm_inference"}],
                profiles,
            ),
            (None, {"UNKNOWN_VLM": None}),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ollama-models",
        type=Path,
        default=Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models"),
        help="Model storage directory used by the Ollama service.",
    )
    args = parser.parse_args()

    profiles = collect_profiles(args.ollama_models)
    output = config.OUTPUT_DIR / "model_profiles.json"
    update_model_profiles(lambda data: data.update(profiles))
    print(output)

    for name, profile in profiles["models"].items():
        if (
            profile["execution_location"] == "edge"
            and not profile["is_alias"]
            and profile["total_model_size_bytes"] is None
        ):
            print(f"{name}: model storage is missing, incomplete, or unreadable")


if __name__ == "__main__":
    main()