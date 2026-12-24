import importlib.util
import tempfile
import unittest
from pathlib import Path

from lib.neurality import Neurality as N


class DenseRegularizerTests(unittest.TestCase):
    def test_sequence_penalty_and_step(self):
        backends = ["python", "numpy"]
        if importlib.util.find_spec("mlx"):
            mx = N.Math.mlx()
            backends.append("mlx_cpu")
            if mx.is_available(mx.gpu):
                backends.append("mlx_gpu")
        for backend in backends:
            with self.subTest(backend=backend):
                x = [[[1, 0], [1, 0]]] * 2
                y = [[[3], [3]]] * 2
                model = N(backend).dense(
                    1,
                    N.Activations.linear,
                    bias=1,
                    initialization=lambda *_: [2, 0],
                    kernel_regularizer=N.Regularizers.l2(0.1),
                    bias_regularizer=N.Regularizers.l1(0.2),
                    activity_regularizer=N.Regularizers.l2(0.5),
                )
                with self.assertRaisesRegex(ValueError, "forward"):
                    model.regularization_loss()
                model.forward(x)
                self.assertAlmostEqual(model.regularization_loss(), 9.6, places=5)
                model.step(x, y, N.Gradients.gradient_mse, learning_rate=0.1)
                neuron = model.perceptrons[0][0]
                self.assertAlmostEqual(float(neuron["w"][0]), 1.36, places=5)
                self.assertAlmostEqual(float(neuron["b"]), 0.38, places=5)

    def test_fused_gradients_against_finite_differences(self):
        for backend in ("python", "numpy"):
            for activation, loss, gradient in (
                (N.Activations.sigmoid, N.Loss.loss_bce, N.Gradients.gradient_bce),
                (N.Activations.softmax, N.Loss.loss_cce, N.Gradients.gradient_cce),
            ):
                with self.subTest(backend=backend, activation=activation):
                    x, y = [[1, 2], [-1, 0]], [[1, 0], [0, 1]]
                    model = N(backend).dense(
                        1,
                        N.Activations.tanh,
                        initialization=lambda *_: [0.2, 0.3],
                        activity_regularizer=N.Regularizers.l1(0.2),
                    )
                    model.dense(
                        2,
                        activation,
                        initialization=lambda *_: [0.6],
                        bias_regularizer=N.Regularizers.l2(0.3),
                        activity_regularizer=N.Regularizers.l1_l2(0.1, 0.4),
                    )
                    model.perceptrons[1][0]["b"] = -0.7
                    model.perceptrons[1][1]["w"][0] = -0.4

                    def objective():
                        return loss(model.forward(x), y) + model.regularization_loss()

                    expected = []
                    for layer in model.perceptrons:
                        for neuron in layer:
                            b = neuron["b"]
                            neuron["b"] = b + 1e-5
                            plus = objective()
                            neuron["b"] = b - 1e-5
                            grad = (plus - objective()) / 2e-5
                            neuron["b"] = b
                            expected.append((neuron, b - 0.1 * grad))
                    model.forward(x)
                    model.backward(y, gradient, learning_rate=0.1)
                    for neuron, value in expected:
                        self.assertAlmostEqual(neuron["b"], value, places=6)

    def test_round_trip_and_validation(self):
        regs = dict(
            bias_regularizer=N.Regularizers.l1_l2(0.3, 0.1),
            activity_regularizer=N.Regularizers.l2(0.2),
        )
        model = N("python").dense(1, N.Activations.linear, bias=2, **regs)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path)
            restored = N.load(path, backend="numpy").backend("python")
        restored.forward([[0, 0]])
        self.assertAlmostEqual(restored.regularization_loss(), 1.8)
        for key, value in regs.items():
            self.assertEqual(restored.layers[0][key], value)
            with self.assertRaisesRegex(TypeError, key):
                model.dense(1, N.Activations.linear, **{key: 0.5})
