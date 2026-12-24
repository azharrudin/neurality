import importlib.util
import tempfile
import unittest
from pathlib import Path

from lib.neurality import Neurality as N


class KernelRegularizerTests(unittest.TestCase):
    def test_penalty_and_sgd_update(self):
        backends = [N.Backends.PYTHON, N.Backends.NUMPY]
        if importlib.util.find_spec("mlx"):
            backends.append(N.Backends.MLX_CPU)
            mx = N.Math.mlx()
            if mx.is_available(mx.gpu):
                backends.append(N.Backends.MLX_GPU)
        for backend in backends:
            with self.subTest(backend=backend):
                x = [[1, 0, 1]] * 2
                model = (
                    N(backend)
                    .fit(x)
                    .dense(
                        1,
                        N.Activations.linear,
                        bias=1,
                        initialization=lambda *_: [2, -1, 0],
                        kernel_regularizer=N.Regularizers.l1_l2(0.2, 0.1),
                    )
                )
                self.assertAlmostEqual(model.regularization_loss(), 1.1, places=5)
                model.forward(x)
                model.backward([[2], [2]], N.Gradients.gradient_mse, learning_rate=0.1)
                # MSE gives [2, 0, 2], the penalty adds [0.6, -0.4, 0] once per batch.
                neuron = model.perceptrons[0][0]
                for value, expected in zip(
                    N.Math.tolist(neuron["w"]), [1.74, -0.96, -0.2]
                ):
                    self.assertAlmostEqual(value, expected, places=5)
                self.assertAlmostEqual(float(neuron["b"]), 0.8, places=5)

    def test_multiple_layers_and_round_trip(self):
        model = N("python")
        self.assertEqual(model.regularization_loss(), 0)
        for reg in (N.Regularizers.l1(0.5), N.Regularizers.l2(0.25), None):
            model.dense(
                2,
                N.Activations.linear,
                initialization=lambda *_: [2, -2],
                kernel_regularizer=reg,
            )
        self.assertEqual(model.regularization_loss(), 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            restored = N.load(path, backend="numpy").backend("python")
        self.assertEqual(restored.regularization_loss(), 8)
        self.assertEqual(
            restored.layers[0]["kernel_regularizer"], N.Regularizers.l1(0.5)
        )
        self.assertEqual(
            restored.layers[1]["kernel_regularizer"], N.Regularizers.l2(0.25)
        )

    def test_invalid_regularizers(self):
        for value in (-1, True, float("inf"), float("nan"), "0.1"):
            with self.assertRaises(ValueError):
                N.Regularizers.l2(value)
        with self.assertRaises(TypeError):
            N("python").dense(1, N.Activations.linear, kernel_regularizer=0.1)
