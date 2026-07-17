from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave


ROOT = Path(__file__).resolve().parents[2]


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


assets = load_tool("model_assets")
compile_flags = load_tool("audit_compile_flags")
compare = load_tool("compare_outputs")
final_gate = load_tool("qwen3_tts_final_gate")
validation_step = load_tool("run_validation_step")
snapshot = load_tool("source_snapshot")
try:
    import numpy  # noqa: F401
except ModuleNotFoundError:
    oracle_compare = None
else:
    oracle_compare = load_tool("qwen3_tts_oracle_compare")


def load_path_tool(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(module)
    return module


qwen3_convert = load_path_tool("qwen3_tts_convert", ROOT / "models" / "qwen3-tts" / "convert.py")


class ToolTests(unittest.TestCase):
    def test_final_gate_requires_every_receipt_and_public_url(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / "receipt.json"
            report = root / "report.json"
            status = root / "status.json"
            ctest = root / "ctest.log"
            deps = root / "deps.log"
            source = root / "source.json"
            receipt.write_text(json.dumps({"exit_code": 0, "interrupted": False}))
            report.write_text(json.dumps({"passed": True}))
            status.write_text(json.dumps({"exit_code": 0, "swap_cleanup_ok": True}))
            ctest.write_text("100% tests passed, 0 tests failed out of 12\n")
            deps.write_text("libc.so.6\n")
            source.write_text(json.dumps({"snapshot_id": "a" * 64, "files": []}))
            result = final_gate.evaluate(
                receipts=[receipt], reports=[report], statuses=[status],
                ctest_logs=[ctest], dependency_logs=[deps], source_manifest=source,
                repo_url="https://github.com/SuLea-IT/Qwen3-TTS-ncnn",
                discussion_url="https://github.com/Tencent/ncnn/discussions/7000",
                commit="b" * 40,
            )
            self.assertTrue(result["passed"])
            deps.write_text("libpython not found\n")
            self.assertFalse(final_gate.evaluate(
                receipts=[receipt], reports=[report], statuses=[status],
                ctest_logs=[ctest], dependency_logs=[deps], source_manifest=source,
                repo_url="https://github.com/SuLea-IT/Qwen3-TTS-ncnn",
                discussion_url="https://github.com/Tencent/ncnn/discussions/7000",
                commit="b" * 40,
            )["passed"])

    def test_validation_step_rejects_sensitive_environment_names(self):
        self.assertEqual(validation_step.parse_env(["THREADS=1"]), {"THREADS": "1"})
        with self.assertRaises(ValueError):
            validation_step.parse_env(["SERVER_PASSWORD=value"])

    def test_validation_step_describes_files_without_reading_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "payload.bin"
            payload.write_bytes(b"evidence")
            row = validation_step.describe(payload)
            self.assertEqual(row["size"], 8)
            self.assertEqual(row["sha256"], validation_step.sha256(payload))
            self.assertEqual(validation_step.describe(root)["type"], "directory")

    def test_compile_flag_audit_rejects_fast_math_and_openmp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compile_commands.json"
            path.write_text(json.dumps([
                {"file": "safe.cpp", "command": "c++ -O2 -c safe.cpp"},
                {"file": "fast.cpp", "command": "c++ -Ofast -ffast-math -c fast.cpp"},
                {"file": "omp.cpp", "arguments": ["c++", "-fopenmp", "-c", "omp.cpp"]},
                {"file": "isa.cpp", "command": "c++ -mavx2 -mfma -c isa.cpp"},
            ]), encoding="utf-8")
            report = compile_flags.audit(path)
            self.assertFalse(report["passed"])
            self.assertEqual(report["commands_checked"], 4)
            self.assertEqual(report["violations"][0]["flags"], ["fast_math", "ofast"])
            self.assertEqual(report["violations"][1]["flags"], ["openmp"])
            self.assertEqual(report["violations"][2]["flags"], ["x86_runtime_isa"])

    def test_compile_flag_audit_accepts_strict_fp_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "compile_commands.json"
            path.write_text(json.dumps([
                {"file": "strict.cpp", "command": "c++ -O2 -fno-fast-math -c strict.cpp"},
            ]), encoding="utf-8")
            self.assertTrue(compile_flags.audit(path)["passed"])

    def test_compile_flag_audit_allows_ncnn_arch_dispatch_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ncnn = root / "ncnn"
            source = ncnn / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
            source.parent.mkdir(parents=True)
            source.touch()
            path = root / "compile_commands.json"
            path.write_text(json.dumps([
                {
                    "file": str(source),
                    "command": f"c++ -march=armv8.2-a+fp16 -c {source}",
                },
            ]), encoding="utf-8")
            report = compile_flags.audit(path, ncnn_source_root=ncnn)
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["allowed_exceptions"]), 1)
            self.assertEqual(report["allowed_exceptions"][0]["flag"], "arm_runtime_isa")

    def test_compile_flag_audit_allows_ncnn_generated_dispatch_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ncnn_source = root / "ncnn-src"
            ncnn_binary = root / "ncnn-build"
            ncnn_source.mkdir()
            source = ncnn_binary / "src" / "layer" / "x86" / "sdpa_x86_avx512.cpp"
            source.parent.mkdir(parents=True)
            source.touch()
            path = root / "compile_commands.json"
            path.write_text(json.dumps([
                {
                    "file": str(source),
                    "command": f"c++ -mavx512f -mfma -mf16c -c {source}",
                },
            ]), encoding="utf-8")
            report = compile_flags.audit(
                path,
                ncnn_source_root=ncnn_source,
                ncnn_binary_root=ncnn_binary,
            )
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["allowed_exceptions"]), 1)
            self.assertEqual(report["allowed_exceptions"][0]["flag"], "x86_runtime_isa")

    def test_compile_flag_audit_rejects_global_isa_pollution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ncnn = root / "ncnn"
            ncnn_binary = root / "ncnn-build"
            specialized = ncnn / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
            generic = ncnn / "src" / "net.cpp"
            generated_generic = ncnn_binary / "src" / "layer" / "x86" / "generic.cpp"
            project = root / "project" / "src" / "runtime.cpp"
            for source in (specialized, generic, generated_generic, project):
                source.parent.mkdir(parents=True, exist_ok=True)
                source.touch()
            path = root / "compile_commands.json"
            path.write_text(json.dumps([
                {"file": str(source), "command": f"c++ -march=armv8.2-a+fp16 -c {source}"}
                for source in (specialized, generic, generated_generic, project)
            ]), encoding="utf-8")
            report = compile_flags.audit(
                path,
                ncnn_source_root=ncnn,
                ncnn_binary_root=ncnn_binary,
            )
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["allowed_exceptions"]), 1)
            self.assertEqual([row["file"] for row in report["violations"]], [
                str(generic.resolve()),
                str(generated_generic.resolve()),
                str(project.resolve()),
            ])

    def test_compile_flag_audit_rejects_wrong_arch_and_similar_roots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ncnn = root / "ncnn"
            arm_source = ncnn / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
            impostor = root / "ncnn-evil" / "src" / "layer" / "arm" / "convolution_arm_asimdhp.cpp"
            for source in (arm_source, impostor):
                source.parent.mkdir(parents=True, exist_ok=True)
                source.touch()
            path = root / "compile_commands.json"
            path.write_text(json.dumps([
                {"file": str(arm_source), "command": f"c++ -mavx2 -c {arm_source}"},
                {"file": str(impostor), "command": f"c++ -march=armv8.2-a+fp16 -c {impostor}"},
            ]), encoding="utf-8")
            report = compile_flags.audit(path, ncnn_source_root=ncnn)
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["allowed_exceptions"]), 0)
            self.assertEqual(
                [row["flags"] for row in report["violations"]],
                [["x86_runtime_isa"], ["arm_runtime_isa"]],
            )

    def test_source_snapshot_is_reproducible_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "main.cpp").write_text("int main() {}\n", encoding="utf-8")
            (root / "build").mkdir()
            (root / "build" / "ignored.o").write_bytes(b"ignored")

            manifest = snapshot.build_manifest(root)
            first = root.parent / f"{root.name}-source-a.zip"
            second = root.parent / f"{root.name}-source-b.zip"
            try:
                snapshot.write_archive(root, manifest, first)
                snapshot.write_archive(root, manifest, second)
                self.assertEqual(first.read_bytes(), second.read_bytes())
                self.assertTrue(snapshot.verify(root, manifest)["passed"])
                (root / "src" / "main.cpp").write_text("int main() { return 1; }\n", encoding="utf-8")
                self.assertFalse(snapshot.verify(root, manifest)["passed"])
            finally:
                first.unlink(missing_ok=True)
                second.unlink(missing_ok=True)

    def test_qwen3_tts_conformance_reference_uses_official_kv_path(self):
        export_dir = ROOT / "models" / "qwen3-tts" / "export"
        official = (export_dir / "export_qwen3_tts_official_kv_ref.py").read_text(encoding="utf-8")
        legacy = (export_dir / "export_qwen3_tts_long_ref.py").read_text(encoding="utf-8")

        ast.parse(official)
        self.assertIn("runtime.model.generate(", official)
        self.assertIn("register_forward_pre_hook", official)
        self.assertIn("past_key_values", official)
        self.assertIn("torch.set_num_interop_threads(1)", official)
        self.assertIn("torch.set_float32_matmul_precision(\"highest\")", official)
        self.assertIn("internal_max_new_tokens = requested_frames + 1", official)
        self.assertIn("--allow-early-eos", official)
        self.assertIn("eos_selected", official)
        self.assertIn("eos_at_max_boundary", official)
        self.assertIn('"lookahead_token": lookahead_token', official)
        self.assertIn("annotate_selected_tokens", official)
        self.assertIn("_codepred_pre", official)
        self.assertIn("rope_cos.npy", official)
        self.assertIn("causal_mask.npy", official)
        self.assertIn('astype("<i4"', official)
        self.assertIn("output directory is not empty", official)
        self.assertNotIn("talker.model(inputs_embeds=seq)", official)
        self.assertIn('"full-recompute-diagnostic-only"', legacy)

    def test_qwen3_tts_converter_is_clean_and_uses_official_oracle(self):
        source = (ROOT / "models" / "qwen3-tts" / "convert.py").read_text(encoding="utf-8")
        self.assertIn("export_qwen3_tts_official_kv_ref.py", source)
        self.assertNotIn('EXPORT / "export_qwen3_tts_long_ref.py"', source)
        self.assertIn('"--expected-sdpa", "28"', source)
        self.assertIn("compare_expected_assets", source)
        self.assertIn('HERE / "conversion-assets-cpu.json"', source)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            qwen3_convert.prepare_directory(output, resume=False, label="output")
            (output / "payload.bin").write_bytes(b"asset")
            with self.assertRaises(FileExistsError):
                qwen3_convert.prepare_directory(output, resume=False, label="output")
            manifest = root / "assets.json"
            manifest.write_text(json.dumps({
                "files": [{
                    "path": "payload.bin",
                    "size": 5,
                    "sha256": qwen3_convert.sha256(output / "payload.bin"),
                }],
            }), encoding="utf-8")
            self.assertTrue(qwen3_convert.compare_expected_assets(output, manifest)["passed"])
            (output / "payload.bin").write_bytes(b"changed")
            self.assertFalse(qwen3_convert.compare_expected_assets(output, manifest)["passed"])

    def test_qwen3_tts_sdpa_rewrite_requires_exact_count_and_rejects_repeat(self):
        script = ROOT / "models" / "qwen3-tts" / "export" / "add_ncnn_sdpa_kvcache.py"
        with tempfile.TemporaryDirectory() as directory:
            param = Path(directory) / "model.ncnn.param"
            param.write_text(
                "7767517\n2 4\n"
                "Input input 0 3 q k v\n"
                "SDPA attn 3 1 q k v out\n",
                encoding="utf-8",
            )
            first = subprocess.run(
                [sys.executable, str(script), str(param), "--expected-sdpa", "1"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("cache_k0", param.read_text(encoding="utf-8"))
            repeat = subprocess.run(
                [sys.executable, str(script), str(param), "--expected-sdpa", "1"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(repeat.returncode, 0)

    @unittest.skipIf(oracle_compare is None, "NumPy is optional outside oracle generation")
    def test_qwen3_tts_oracle_comparator_checks_repeat_and_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def make_run(
                name: str,
                requested_frames: int,
                actual_frames: int,
                codes: list[int],
                *,
                termination: str = "max_frames",
            ) -> dict:
                path = root / name
                path.mkdir()
                eos = termination == "eos"
                selected_count = actual_frames + 1
                max_reached = selected_count == requested_frames + 1
                metadata = {
                    "source_revision": "source",
                    "model_revision": "model",
                    "text": "hello",
                    "assistant_text": "assistant",
                    "language": "English",
                    "speaker": "Ryan",
                    "requested_frames": requested_frames,
                    "internal_max_new_tokens": requested_frames + 1,
                    "actual_frames": actual_frames,
                    "termination": {
                        "reason": termination,
                        "lookahead_step": actual_frames,
                        "lookahead_token": 2150 if eos else 7,
                        "eos_token_id": 2150,
                        "selected_token_count": selected_count,
                        "eos_selected": eos,
                        "max_new_tokens_reached": max_reached,
                    },
                    "validation": {"allow_early_eos": eos and actual_frames < requested_frames},
                    "generation": {"do_sample": False},
                    "determinism": {"threads": 1},
                }
                (path / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                np_codes = __import__("numpy").asarray(codes, dtype="int32").reshape(actual_frames, 16)
                __import__("numpy").save(path / "talker_codes_i32.npy", np_codes)
                __import__("numpy").save(path / "talker_hidden_f32.npy", np_codes[:, :2].astype("float32"))
                __import__("numpy").save(path / "bpe_input_ids.npy", __import__("numpy").asarray([1, 2]))
                (path / "waveform_f32.bin").write_bytes(b"float-wave")
                (path / "waveform_pcm16.wav").write_bytes(b"pcm-wave")
                trace_dir = path / "trace"
                trace_dir.mkdir()
                records = []
                for step in range(actual_frames + 1):
                    record = {"kind": "talker", "step": step, "predicted_token": step * 16}
                    if step:
                        codec = np_codes[step - 1].reshape(1, 16)
                        codec_path = trace_dir / f"codec_{step}.npy"
                        __import__("numpy").save(codec_path, codec)
                        record["codec_ids"] = {"path": codec_path.relative_to(trace_dir).as_posix()}
                    if step < actual_frames:
                        record["selected_token"] = int(np_codes[step, 0])
                    else:
                        record["lookahead_token"] = 2150 if eos else actual_frames * 16
                    records.append(record)
                records.extend(
                    {"kind": "code_predictor", "frame": frame, "stage": stage}
                    for frame in range(actual_frames)
                    for stage in range(15)
                )
                (path / "trace_manifest.json").write_text(
                    json.dumps({"records": records}), encoding="utf-8"
                )
                return oracle_compare.load_run(path)

            short = make_run("short", 1, 1, list(range(16)))
            repeat = make_run("repeat", 1, 1, list(range(16)))
            long = make_run("long", 100, 2, list(range(32)), termination="eos")
            self.assertTrue(oracle_compare.compare_exact(short, repeat)["passed"])
            self.assertTrue(oracle_compare.compare_prefix(short, long)["passed"])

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

    def test_asset_snapshot_excludes_receipt_and_rejects_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "weights.bin").write_bytes(b"weights")
            (root / "conversion.json").write_text("{}", encoding="utf-8")
            rows = assets.snapshot(root, exclude={"conversion.json"})
            self.assertEqual([row["path"] for row in rows], ["weights.bin"])
            link = root / "link.bin"
            try:
                link.symlink_to(root / "weights.bin")
            except OSError:
                self.skipTest("symlinks unavailable")
            with self.assertRaises(ValueError):
                assets.snapshot(root, exclude={"conversion.json"})

    def test_asset_verification_rejects_missing_corrupt_and_symlink_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = root / "weights.bin"
            original = b"ncnn-model"
            payload.write_bytes(original)
            manifest = {
                "schema_version": 1,
                "files": [{
                    "path": "weights.bin",
                    "size": len(original),
                    "sha256": assets.sha256(payload),
                }],
            }

            payload.unlink()
            self.assertFalse(assets.verify(manifest, root)[0]["ok"])
            with self.assertRaises(RuntimeError):
                assets.package(manifest, root, root / "missing.zip")

            payload.write_bytes(original[:-1])
            self.assertFalse(assets.verify(manifest, root)[0]["ok"])
            payload.write_bytes(b"N" + original[1:])
            self.assertEqual(payload.stat().st_size, len(original))
            self.assertFalse(assets.verify(manifest, root)[0]["ok"])

            target = root / "target.bin"
            target.write_bytes(original)
            payload.unlink()
            try:
                payload.symlink_to(target)
            except OSError:
                self.skipTest("symlinks unavailable")
            row = assets.verify(manifest, root)[0]
            self.assertTrue(row["symlink"])
            self.assertFalse(row["ok"])

    def test_asset_manifest_schema_rejects_duplicates_and_bad_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "assets.json"
            for data in (
                {"schema_version": 2, "files": []},
                {"schema_version": 1, "files": [{"path": "a", "sha256": "bad"}]},
                {"schema_version": 1, "files": [
                    {"path": "a", "size": 0, "sha256": "0" * 64},
                    {"path": "a", "size": 0, "sha256": "0" * 64},
                ]},
            ):
                manifest.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ValueError):
                    assets.load_manifest(manifest)

    def test_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                assets.safe_path(Path(directory), "../outside")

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


if __name__ == "__main__":
    unittest.main()
