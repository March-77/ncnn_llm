from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import wave


ROOT = Path(__file__).resolve().parents[2]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


assets = load_tool("model_assets")
compare = load_tool("compare_outputs")

qwen_compare_spec = importlib.util.spec_from_file_location(
    "qwen3_tts_compare", ROOT / "models" / "qwen3-tts" / "compare.py"
)
qwen_compare = importlib.util.module_from_spec(qwen_compare_spec)
assert qwen_compare_spec.loader
qwen_compare_spec.loader.exec_module(qwen_compare)

checkpoint_spec = importlib.util.spec_from_file_location(
    "qwen3_tts_checkpoint",
    ROOT / "models" / "qwen3-tts" / "download_checkpoint.py",
)
checkpoint = importlib.util.module_from_spec(checkpoint_spec)
assert checkpoint_spec.loader
checkpoint_spec.loader.exec_module(checkpoint)

convert_spec = importlib.util.spec_from_file_location(
    "qwen3_tts_convert",
    ROOT / "models" / "qwen3-tts" / "convert.py",
)
qwen_convert = importlib.util.module_from_spec(convert_spec)
assert convert_spec.loader
convert_spec.loader.exec_module(qwen_convert)


class ToolTests(unittest.TestCase):
    def test_asset_verification_and_reproducible_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "weights.bin"
            payload.write_bytes(b"ncnn-model")
            manifest = {
                "schema_version": 1,
                "files": [{
                    "path": "weights.bin",
                    "size": payload.stat().st_size,
                    "sha256": assets.sha256(payload),
                }],
            }
            self.assertTrue(assets.verify(manifest, root)[0]["ok"])
            first, second = root / "a.zip", root / "b.zip"
            assets.package(manifest, root, first)
            assets.package(manifest, root, second)
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                assets.safe_path(Path(directory), "../outside")

    def test_asset_download_resumes_partial_file(self):
        class Response(io.BytesIO):
            status = 206

        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "weights.bin.part"
            partial.write_bytes(b"abc")
            with mock.patch.object(
                assets.urllib.request,
                "urlopen",
                return_value=Response(b"def"),
            ) as open_mock:
                assets._download_once("https://example.invalid/weights.bin", partial, 6)
            self.assertEqual(partial.read_bytes(), b"abcdef")
            self.assertEqual(
                open_mock.call_args.args[0].headers["Range"],
                "bytes=3-",
            )

    def test_asset_download_restarts_when_range_is_ignored(self):
        class Response(io.BytesIO):
            status = 200

        with tempfile.TemporaryDirectory() as directory:
            partial = Path(directory) / "weights.bin.part"
            partial.write_bytes(b"stale")
            with mock.patch.object(
                assets.urllib.request,
                "urlopen",
                return_value=Response(b"fresh"),
            ):
                assets._download_once("https://example.invalid/weights.bin", partial, 5)
            self.assertEqual(partial.read_bytes(), b"fresh")

    def test_checkpoint_verification_is_revision_and_hash_pinned(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "weights.bin"
            payload.write_bytes(b"official-checkpoint")
            manifest = {
                "schema_version": 1,
                "model_id": "owner/model",
                "revision": "0123456789abcdef",
                "files": [
                    {
                        "path": "weights.bin",
                        "size": payload.stat().st_size,
                        "sha256": checkpoint.sha256(payload),
                    }
                ],
            }
            self.assertTrue(checkpoint.verify(manifest, root)[0]["ok"])
            payload.write_bytes(b"tampered-checkpoint")
            self.assertFalse(checkpoint.verify(manifest, root)[0]["ok"])

    def test_checkpoint_rejects_moving_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = Path(directory) / "checkpoint.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "model_id": "owner/model",
                        "revision": "main",
                        "files": [],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                checkpoint.load_checkpoint(manifest_path)

    def test_text_and_token_exactness(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = root / "a.txt", root / "b.txt"
            a.write_text("exact\n", encoding="utf-8")
            b.write_text("exact\n", encoding="utf-8")
            self.assertTrue(compare.text_result(a, b)["exact"])
            b.write_text("exact", encoding="utf-8")
            self.assertFalse(compare.text_result(a, b)["exact"])
            a.write_text(json.dumps({"tokens": [1, 2]}), encoding="utf-8")
            b.write_text(json.dumps([1, 2]), encoding="utf-8")
            self.assertTrue(compare.token_result(a, b)["exact"])

    def test_wav_requires_identical_pcm(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "a.wav", root / "b.wav"]
            for path in paths:
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(24000)
                    stream.writeframes(b"\x01\x00\x02\x00")
            self.assertTrue(compare.wav_result(*paths)["exact"])
            with wave.open(str(paths[1]), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(24000)
                stream.writeframes(b"\x01\x00\x03\x00")
            self.assertFalse(compare.wav_result(*paths)["exact"])

    def test_qwen_code_divergence_reports_frame_and_codebook(self):
        reference = tuple(range(48))
        actual = list(reference)
        actual[37] = -1
        result = qwen_compare.code_result(reference, tuple(actual), codebooks=16)
        self.assertFalse(result["exact"])
        self.assertEqual(result["exact_prefix_frames"], 2)
        self.assertEqual(
            result["first_divergence"],
            {
                "flat_index": 37,
                "frame": 2,
                "codebook": 5,
                "reference": 37,
                "actual": -1,
            },
        )
        self.assertEqual(result["mismatches_by_codebook"][5], 1)

    def test_qwen_code_divergence_reports_truncation(self):
        result = qwen_compare.code_result(tuple(range(32)), tuple(range(16)), codebooks=16)
        self.assertEqual(result["first_divergence"]["frame"], 1)
        self.assertIsNone(result["first_divergence"]["actual"])

    def test_qwen_25_frame_cpu_fixture_is_exact(self):
        data = ROOT / "models" / "qwen3-tts" / "testdata"
        reference = qwen_compare.read_i32(
            data / "pytorch-cpu-exact-25f-codes-i32.bin"
        )
        actual = qwen_compare.read_i32(
            data / "ncnn-windows-exact-25f-codes-i32.bin"
        )
        result = qwen_compare.code_result(reference, actual, codebooks=16)
        self.assertTrue(result["exact"])
        self.assertEqual(result["exact_prefix_frames"], 25)
        self.assertIsNone(result["first_divergence"])

    def test_qwen_converter_reads_and_validates_talker_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "talker_config": {
                    "codec_eos_token_id": 2150,
                    "num_code_groups": 16,
                }
            }
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(qwen_convert.load_talker_contract(root), (2150, 16))

            config["talker_config"]["num_code_groups"] = 15
            (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "num_code_groups=15"):
                qwen_convert.load_talker_contract(root)


if __name__ == "__main__":
    unittest.main()
