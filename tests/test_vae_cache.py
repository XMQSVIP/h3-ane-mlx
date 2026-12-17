"""Lifecycle tests with a fake Core ML bridge. No model files or MLX required."""

import io
import tempfile
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, call, patch

from h3ane import paths
from h3ane.__main__ import parser, render, request
from h3ane.vae_cache import model_session


class Reuse(TestCase):
    def setUp(self):
        self.bridge = Mock()
        self.bridge.load.return_value = 0.25

    def session(self, retain=True):
        return model_session(retain=retain, factory=lambda: self.bridge)

    def test_retained_across_groups_and_clips(self):
        with self.session() as models:
            for clip in range(2):
                with models.use():
                    for group in range(2):
                        for i in range(36):
                            elapsed = models.load(i)
                            self.assertEqual(
                                elapsed, 0.25 if clip == group == 0 else 0.0
                            )
                            models.finished(i)
            self.assertEqual((models.loads, models.hits), (36, 108))
            self.bridge.api.unload.assert_not_called()
        self.assertEqual(
            self.bridge.api.unload.call_args_list, [call(i) for i in range(36)]
        )
        with self.assertRaises(RuntimeError), models.use():
            pass

    def test_streaming_keeps_original_order(self):
        with self.session(False) as models, models.use():
            models.load(0)
            models.load(1)
            models.finished(0)
            self.assertEqual(models.loaded, {1})
            models.finished(1)
            models.load(0)
            models.finished(0)
            self.assertEqual((models.loads, models.hits), (3, 0))
        self.assertEqual(
            self.bridge.api.unload.call_args_list, [call(0), call(1), call(0)]
        )

    def test_failure_and_cancellation_release_prefetched_models(self):
        for error in [RuntimeError, KeyboardInterrupt]:
            with self.session() as models:
                with self.assertRaises(error), models.use():
                    models.load(0)
                    models.load(1)
                    raise error()
                self.assertFalse(models.loaded)
                with models.use():
                    self.assertEqual(models.load(1), 0.25)
                    models.finished(1)
        self.assertEqual(self.bridge.api.unload.call_count, 6)

    def test_failed_load_never_becomes_hit(self):
        with self.session() as models:
            self.bridge.load.side_effect = [RuntimeError("load failed"), 0.25]
            with self.assertRaises(RuntimeError), models.use():
                models.load(0)
            with models.use():
                self.assertEqual(models.load(0), 0.25)
                self.assertEqual(models.hits, 0)

    def test_single_owner_and_no_overlapping_uses(self):
        with self.session() as models:
            with self.assertRaises(RuntimeError), self.session():
                pass
            with self.assertRaises(RuntimeError):
                models.load(0)
            with models.use():
                with self.assertRaises(RuntimeError), models.use():
                    pass
                with self.assertRaises(RuntimeError):
                    models.load(36)

    def test_opt_in_recipe_only(self):
        with tempfile.TemporaryDirectory() as d:

            def args(*extra):
                return parser().parse_args(
                    [
                        "render",
                        "--prompt",
                        "Clear sky",
                        "-o",
                        str(Path(d) / "clip.mp4"),
                        *extra,
                    ]
                )

            base = args("--seconds", "5")
            option = args("--seconds", "5", "--reuse-vae")
            self.assertFalse(base.reuse_vae)
            self.assertEqual(request(base), request(option))
            for flags in [[], ["--smoke"], ["--seconds", "3"]]:
                with self.assertRaisesRegex(ValueError, "--seconds 5"):
                    request(args("--reuse-vae", *flags))
            for flag in ("--native", "--metal-q6", "--packed-q6", "--flash-attention"):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    args("--reuse-vae", flag, "--seconds", "5")
            with (
                patch.object(paths, "check_host"),
                patch.object(paths, "check_idle"),
                patch(
                    "h3ane.__main__.subprocess.run",
                    return_value=SimpleNamespace(returncode=1),
                ) as start,
            ):
                self.assertEqual(render(option), 1)
                self.assertEqual(start.call_args.args[0][5], "reuse_vae")

    def test_replay_rejects_other_shapes(self):
        from benchmarks.vae_reuse import validate

        meta = dict(
            frames=124, latent_frames=37, latent_h=28, latent_w=48, patch=[1, 2, 2]
        )
        rows = dict(video_rows=SimpleNamespace(shape=(12432, 96)))
        validate(meta, rows)
        for bad in (dict(frames=73), dict(latent_w=64), dict(patch=[2, 1, 2])):
            with self.assertRaises(ValueError):
                validate({**meta, **bad}, rows)
        with self.assertRaises(ValueError):
            validate(meta, dict(video_rows=SimpleNamespace(shape=(12768, 96))))
