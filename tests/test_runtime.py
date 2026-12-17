"""Hardware-independent checks. No installed engine or model is loaded."""

import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from h3ane import entry, paths
from h3ane.__main__ import parser, render, request, summary


class Scheduling(TestCase):
    def setUp(self):
        self.settings = dict(
            width=768,
            height=448,
            playback_fps=24,
            frames=73,
            media_mode="first_frame",
            chain_windows=1,
            forwards=3,
            draft_decode="full",
            vae_decode_dtype="float16-mixed",
            skip_blocks=[],
            stream_dit=True,
            stream_vae_decoder=True,
            dit_pipeline=True,
            dit=paths.DIT,
            compact_root=paths.COMPACT,
        )
        self.args = SimpleNamespace(
            lora=[f"{paths.LORA}:1.0"], sigma_subset="50:0,16,33,49"
        )

    def test_split_uses_only_compiled_buckets(self):
        self.assertEqual(entry.choose(22, 2541), 1344)
        self.assertEqual(entry.choose(73, 8431), 4480)
        self.assertEqual(entry.choose(124, 13600), 7216)
        for pair in [(73, 0), (100, 8400), (22, 9750), (124, 100)]:
            self.assertEqual(entry.choose(*pair), 0)

    def test_only_standard_fast(self):
        self.assertIsNone(entry.eligible(self.settings, self.args))
        for key, value in dict(
            width=1024,
            media_mode="other",
            chain_windows=2,
            skip_blocks=[4],
            forwards=2,
            step_cache_threshold=0.1,
            stream_dit=False,
            dit="other",
        ).items():
            with self.subTest(key=key):
                self.assertIsNotNone(
                    entry.eligible({**self.settings, key: value}, self.args)
                )
        self.args.lora.append("extra")
        self.assertEqual(entry.eligible(self.settings, self.args), "adapter")

    def test_native_bypass_does_not_import_engine(self):
        raw = Mock(return_value=42)
        mod = SimpleNamespace(__file__=paths.RUNNER, render_window=raw)
        record = SimpleNamespace(data={"settings": self.settings}, flush=Mock())
        entry.bind(mod, "native_requested")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(mod.render_window(self.args, record, label="test"), 42)
        raw.assert_called_once_with(self.args, record, label="test")
        self.assertEqual(record.data["h3ane"]["reason"], "native_requested")

    def test_manifest_fails_closed(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertFalse(paths.valid_assets(root))
            doc = {"models": {}, "assets": {"unit": [10, 20]}}
            (root / "manifest.json").write_text(json.dumps(doc))
            with patch.object(paths, "inventory", return_value=doc):
                self.assertTrue(paths.valid_assets(root))
            with patch.object(paths, "inventory", return_value={"assets": {}}):
                self.assertFalse(paths.valid_assets(root))


class CommandLine(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.video = self.root / "shot.mp4"
        self.metrics = self.root / "shot.metrics.json"

    def opts(self, *extra):
        return parser().parse_args(
            ["render", "--prompt", "Wind in the reeds", "-o", str(self.video), *extra]
        )

    def test_duration_and_standard_recipe(self):
        for seconds, frames in [(3, 73), (5, 124)]:
            _, _, cmd = request(self.opts("--seconds", str(seconds)))
            for key, num in [
                ("--frames", frames),
                ("--chain-total-frames", seconds * 24),
                ("--width", 768),
                ("--height", 448),
                ("--playback-fps", 24),
                ("--dit", paths.DIT),
                ("--sigma-subset", "50:0,16,33,49"),
            ]:
                self.assertEqual(cmd[cmd.index(key) + 1], str(num))

    def test_smoke_and_image(self):
        image = self.root / "frame input.png"
        with self.assertRaises(FileNotFoundError):
            request(self.opts("--image", str(image)))
        image.touch()
        _, _, cmd = request(self.opts("--image", str(image), "--smoke"))
        self.assertEqual(cmd[cmd.index("--first-frame") + 1], str(image.resolve()))
        self.assertNotIn("--chain-total-frames", cmd)
        self.assertEqual(cmd[cmd.index("--frames") + 1], "22")

    def test_metal_is_explicit_and_preserves_the_recipe(self):
        with self.assertRaisesRegex(ValueError, "--smoke"):
            request(self.opts("--metal-q6"))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.opts("--native", "--metal-q6", "--smoke")
        standard = request(self.opts("--smoke"))
        experiment = self.opts("--metal-q6", "--smoke")
        self.assertEqual(standard, request(experiment))
        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch(
                "h3ane.__main__.subprocess.run",
                return_value=SimpleNamespace(returncode=76),
            ) as start,
        ):
            self.assertEqual(render(experiment), 76)
            start.assert_called_once()
            self.assertEqual(start.call_args.args[0][5], "metal_q6")
            self.assertEqual(start.call_args.args[0][6:], standard[2])

    def test_flash_only_on_five_seconds(self):
        for flags in ([], ["--smoke"], ["--seconds", "3"]):
            with self.assertRaisesRegex(ValueError, "--seconds 5"):
                request(self.opts("--flash-attention", *flags))
        for flag in ("--native", "--packed-q6", "--metal-q6"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.opts("--flash-attention", flag, "--seconds", "5")

    def test_flash_mode_preserves_recipe_and_retry(self):
        base = self.opts("--seconds", "5")
        opts = self.opts("--seconds", "5", "--flash-attention")
        self.assertEqual(request(opts), request(base))
        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch(
                "h3ane.__main__.subprocess.run",
                return_value=SimpleNamespace(returncode=86),
            ) as start,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(render(opts), 86)
            self.assertEqual(
                [call.args[0][5] for call in start.call_args_list],
                ["flash_attention", "accelerator_retry"],
            )
            for call in start.call_args_list:
                self.assertEqual(call.args[0][6:], request(base)[2])

    def test_packed_requires_explicit_smoke_and_one_mode(self):
        with self.assertRaisesRegex(ValueError, "--smoke"):
            request(self.opts("--packed-q6", "--seconds", "5"))
        for flag in ("--native", "--metal-q6"):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                self.opts("--smoke", "--packed-q6", flag)

    def test_packed_preserves_inputs_and_native_retry(self):
        opts = self.opts("--smoke", "--packed-q6")
        reference = request(self.opts("--smoke"))
        self.assertEqual(request(opts), reference)
        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch(
                "h3ane.__main__.subprocess.run",
                return_value=SimpleNamespace(returncode=86),
            ) as start,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(render(opts), 86)
            calls = [c.args[0] for c in start.call_args_list]
            self.assertEqual([c[5] for c in calls], ["packed_q6", "accelerator_retry"])
            for cmd in calls:
                self.assertEqual(cmd[6:], reference[2])

    def test_metal_native_retry_does_not_reenable_experiment(self):
        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch(
                "h3ane.__main__.subprocess.run",
                return_value=SimpleNamespace(returncode=86),
            ) as start,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(render(self.opts("--metal-q6", "--smoke")), 86)
            self.assertEqual(
                [call.args[0][5] for call in start.call_args_list],
                ["metal_q6", "accelerator_retry"],
            )

    def test_sidecars_are_not_overwritten(self):
        for item in (self.video, self.metrics, self.video.with_suffix(".wav")):
            item.touch()
            with self.assertRaises(FileExistsError):
                request(self.opts())
            item.unlink()

    def test_stop_on_host_error_or_existing_output(self):
        def launch(cmd, **kwargs):
            self.video.touch()
            return SimpleNamespace(returncode=86)

        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch("h3ane.__main__.subprocess.run", side_effect=launch) as start,
        ):
            self.assertEqual(render(self.opts()), 86)
            start.assert_called_once()
        self.video.unlink()
        for code, flags in [(76, []), (77, []), (-2, []), (86, ["--native"])]:
            with (
                patch.object(paths, "check_host"),
                patch.object(paths, "check_idle"),
                patch(
                    "h3ane.__main__.subprocess.run",
                    return_value=SimpleNamespace(returncode=code),
                ) as start,
            ):
                self.assertNotEqual(render(self.opts(*flags)), 0)
                start.assert_called_once()

    def test_single_retry_keeps_recipe(self):
        with (
            patch.object(paths, "check_host"),
            patch.object(paths, "check_idle"),
            patch(
                "h3ane.__main__.subprocess.run",
                return_value=SimpleNamespace(returncode=86),
            ) as start,
            redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(render(self.opts()), 86)
            first, second = [call.args[0] for call in start.call_args_list]
            self.assertEqual(first[5], "auto")
            self.assertEqual(second[5], "accelerator_retry")
            self.assertEqual(first[6:], second[6:])

    def test_report_incomplete_and_partial(self):
        info = dict(dit="ane_gpu", projections=300, vae="native", status="accelerated")
        for status, ok in [("running", False), ("done", True)]:
            self.metrics.write_text(json.dumps(dict(status=status, h3ane=info)))
            result = summary(self.metrics)
            self.assertEqual(result["denoising"], ok)
            self.assertFalse(result["decoding"])
