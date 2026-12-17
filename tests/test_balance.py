"""Tiny MLX arrays exercise the benchmark without loading H3 or Core ML."""

import io
from contextlib import redirect_stdout
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("mlx"), "Run with the engine Python for MLX checks")
class Balance(TestCase):
    def setUp(self):
        from benchmarks import paired_blocks

        self.bench = paired_blocks
        self.mx = paired_blocks.mx

    def test_order_and_baseline_propagation(self):
        mx, bench = self.mx, self.bench
        results = []
        slots = {7216: {}, 7616: {}}
        w = SimpleNamespace(
            split=7216,
            flash_attention=True,
            flash_calls=0,
            fused_outputs=0,
            now=lambda: 10.0,
            run=lambda n: (mx.zeros((1, n)), (8.0, 8.5, 9.0)),
        )

        def trial(worker, *args):
            self.assertIs(worker.slots, slots[worker.split])
            for n in (21504, 28672):
                y, _ = worker.run(n)
                mx.eval(y, mx.zeros((1,)))
                worker.count += 1
            worker.flash_calls += int(worker.flash_attention)
            return mx.array([2 if worker.split == 7616 else 1], mx.bfloat16)

        run = bench.measured(trial, results, 6, balance=True)
        x = mx.broadcast_to(mx.zeros((1,)), (1, 13641, 5376))
        with (
            patch.object(bench, "shared_slots", return_value=slots) as setup,
            redirect_stdout(io.StringIO()),
        ):
            for _ in range(6):
                self.assertEqual(run(w, None, x, x, x, x).item(), 1)
                self.assertEqual(w.split, 7216)
                self.assertTrue(w.flash_attention)
            with self.assertRaises(bench.Complete):
                run(w, None, x, x, x, x)
            setup.assert_called_once_with(w)
        self.assertEqual(len({tuple(r) for r in results[1:]}), 6)
        self.assertEqual(w.flash_calls, 14)
        for row in results:
            self.assertEqual(row["current"]["sha"], row["flash"]["sha"])
            self.assertEqual(row["combo"]["rel"], 1)
            self.assertEqual(row["combo"]["qkv"]["gpu_minus_ane_ms"], 1000)
            self.assertEqual(row["combo"]["fc1"]["ane_ms"], 1000)

    def test_rejects_unexpected_rows(self):
        run = self.bench.measured(None, [], 6, balance=True)
        with self.assertRaisesRegex(ValueError, "13641"):
            run(
                SimpleNamespace(split=1344), None, self.mx.zeros((1,)), None, None, None
            )
