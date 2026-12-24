from contextlib import redirect_stdout
from io import StringIO
import importlib.util
import unittest

import numpy as np

from lib.neurality import Neurality as N


class ForwardVerboseTests(unittest.TestCase):
    def test_cnn_trace(self):
        x = np.arange(1, 17).reshape(1, 4, 4, 1)
        for backend in ("python", "numpy"):
            with self.subTest(backend=backend):
                model = N(backend).fit(x)
                model.conv2d(
                    1,
                    1,
                    initialization=lambda *_: [1],
                    activation_function=N.Activations.relu,
                )
                model.max_pooling2d().flatten().dense(2, N.Activations.softmax)
                log = StringIO()
                with redirect_stdout(log):
                    expected = model.forward(x)
                    self.assertEqual(log.getvalue(), "")
                    actual = model.forward(x, training=False, verbose=True)
                np.testing.assert_allclose(actual, expected)
                trace = log.getvalue()
                for text in (
                    "Inference",
                    "[01] Conv2D",
                    "ReLU",
                    "(1, 4, 4, 1)",
                    "[02] MaxPooling2D",
                    "[03] Flatten",
                    "[04] Dense",
                    "Softmax",
                    "Mean    8.500000",
                    "5.0000, ...]",
                ):
                    self.assertIn(text, trace)
                self.assertEqual(trace.count("Statistics"), 4)
                with self.assertRaisesRegex(ValueError, "verbose"):
                    model.forward(x, verbose=3)

    @unittest.skipUnless(importlib.util.find_spec("mlx"), "MLX unavailable")
    def test_mlx_backward_after_trace(self):
        x = [[1.0, 2.0]]
        model = (
            N("mlx_cpu")
            .fit(x)
            .dense(3, N.Activations.relu)
            .dense(2, N.Activations.softmax)
        )
        log = StringIO()
        with redirect_stdout(log):
            model.forward(x, verbose=True)
        self.assertIn("(1, 3)", log.getvalue())
        model.backward([[0.0, 1.0]], N.Gradients.gradient_cce)
