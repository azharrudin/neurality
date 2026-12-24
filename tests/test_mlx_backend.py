"""Optional float32/device tests; legacy numerical tests cover Python/NumPy."""

import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lib.neurality import Neurality as N

MLX_AVAILABLE = importlib.util.find_spec("mlx") is not None


class OptionalDependencyTests(unittest.TestCase):
    def test_no_mlx_import_for_other_backends(self):
        code = """
import builtins
original = builtins.__import__
def blocked(name, *args, **kwargs):
    if name.split('.')[0] == 'mlx':
        raise ImportError('MLX blocked')
    return original(name, *args, **kwargs)
builtins.__import__ = blocked
from lib.neurality import Neurality as N
for backend in (N.Backends.PYTHON, N.Backends.NUMPY):
    m = N(backend=backend).dense(1, N.Activations.sigmoid)
    m.forward([[0, 1]])
    m.backward([[1]], N.Gradients.gradient_bce)
try:
    N(backend='mlx_cpu')
except ImportError as error:
    assert 'MLX is required' in str(error)
else:
    raise AssertionError('Missing dependency was accepted')
"""
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_device_parameter_removed(self):
        import inspect

        for function in (N, N.backend, N.load, N.Math.array):
            self.assertNotIn("device", inspect.signature(function).parameters)
        with self.assertRaises(TypeError):
            N(backend="numpy", device="gpu")
        with self.assertRaises(TypeError):
            N(backend="python").backend("numpy", device="cpu")
        with self.assertRaises(ValueError):
            N(backend="mlx")


@unittest.skipUnless(MLX_AVAILABLE, "Install mlx to test the optional backend")
class MlxBackendTests(unittest.TestCase):
    def assert_close(self, actual, expected, atol=3e-6):
        np.testing.assert_allclose(
            N.Math.tolist(actual), N.Math.tolist(expected), rtol=3e-5, atol=atol
        )

    def transformer(self, attention="multihead_attention"):
        random.seed(8)
        m = N(backend="python").embedding(4, 4).positional_embedding(4)
        m.residual_start().norm()
        if attention == "multihead_attention":
            m.multihead_attention(2, causal=True)
        else:
            m.attention(key_size=3, causal=True)
        m.dropout(0.0).residual_end()
        m.residual_start().norm().dense(8, N.Activations.gelu)
        m.dense(4, N.Activations.linear).residual_end()
        return m.norm().dense(4, N.Activations.softmax)

    def compare_parameters(self, a, b):
        for left, right in zip(a.layers, b.layers):
            for name in a._parameter_names(left):
                self.assert_close(left[name], right[name])
            if left["type"] == "dense":
                for ln, rn in zip(left["neurons"], right["neurons"]):
                    self.assert_close(ln["w"], rn["w"])
                    self.assert_close(ln["b"], rn["b"])

    def test_transformer_forward_backward_optimizer_and_roundtrip(self):
        import mlx.core as mx

        x = [[1, 1, 2], [2, 0, 1]]  # repeated IDs must accumulate gradients
        y = np.eye(4)[[[1, 2, 0], [0, 1, 2]]].tolist()
        mask = [[1, 1, 0], [0, 1, 1]]  # includes an entirely masked causal query
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            for attention in ("attention", "multihead_attention"):
                self.transformer(attention).save(path)
                for optimizer in (
                    N.Optimizers.SGD,
                    N.Optimizers.Momentum,
                    N.Optimizers.RMSprop,
                    N.Optimizers.Adam,
                ):
                    a = N.load(path, backend="numpy")
                    b = N.load(path, backend="mlx_cpu", seed=0)
                    a.optimizer(optimizer(learning_rate=0.001))
                    b.optimizer(optimizer(learning_rate=0.001))
                    for _ in range(3):
                        pa = a.forward(x, padding_mask=mask)
                        pb = b.forward(x, padding_mask=mask)
                        self.assertIsInstance(pb, mx.array)
                        self.assertEqual(pb.dtype, mx.float32)
                        self.assertEqual(b.device, mx.cpu)
                        self.assert_close(pb, pa)
                        self.assert_close(
                            N.Loss.loss_cce(pb, y), N.Loss.loss_cce(pa, y)
                        )
                        a.backward(y, N.Gradients.gradient_cce)
                        b.backward(y, N.Gradients.gradient_cce)
                        self.compare_parameters(a, b)
                b.save(path)
                for backend in ("python", "numpy", "mlx_cpu"):
                    restored = N.load(path, backend=backend)
                    self.assert_close(
                        restored.forward(x, padding_mask=mask),
                        b.forward(x, padding_mask=mask),
                    )

    def test_dense_activations_losses_and_custom_gradient(self):
        for name in (
            "relu",
            "gelu",
            "sigmoid",
            "tanh",
            "linear",
            "leaky_relu",
            "softmax",
        ):
            losses = (
                ("mse", "bce", "cce") if name in ("sigmoid", "softmax") else ("mse",)
            )
            for loss_name in losses:
                with self.subTest(activation=name, loss=loss_name):
                    m = N(backend="python").dense(2, getattr(N.Activations, name))
                    with tempfile.TemporaryDirectory() as directory:
                        path = Path(directory) / "dense.json"
                        m.save(path)
                        a = N.load(path, backend="numpy")
                        b = N.load(path, backend="mlx_cpu")
                    x, y = [[0.2, 0.7], [-0.1, 0.3]], [[0, 1], [1, 0]]
                    loss = getattr(N.Loss, "loss_" + loss_name)
                    grad = getattr(N.Gradients, "gradient_" + loss_name)
                    self.assert_close(loss(b.forward(x), y), loss(a.forward(x), y))
                    # A wrapper exercises the non-fused softmax derivative too.
                    a.backward(y, lambda p, t: grad(p, t), learning_rate=0.001)
                    b.backward(y, lambda p, t: grad(p, t), learning_rate=0.001)
                    self.compare_parameters(a, b)
        endpoint = N.Math.array([[0.0, 1.0]], N.Backends.MLX_CPU)
        self.assertTrue(np.isfinite(N.Loss.loss_bce(endpoint, [[0, 1]])))
        self.assertTrue(N.Math.finite(N.Gradients.gradient_bce(endpoint, [[0, 1]])))

    def test_compiled_step_matches_separate_calls(self):
        x = [[1, 1, 2], [2, 0, 1]]
        y = np.eye(4)[[[1, 2, 0], [0, 1, 2]]]
        mask = [[1, 1, 0], [0, 1, 1]]
        a, b = [
            self.transformer().backend("mlx_cpu").optimizer(N.Optimizers.Adam())
            for _ in range(2)
        ]
        for _ in range(3):
            expected = a.forward(x, padding_mask=mask)
            a.backward(y, N.Gradients.gradient_cce)
            actual = b.step(x, y, N.Gradients.gradient_cce, padding_mask=mask)
            self.assert_close(actual, expected)
            self.compare_parameters(a, b)
        self.assertEqual(b._optimizer.steps, 3)
        with self.assertRaisesRegex(ValueError, "forward"):
            b.backward(y, N.Gradients.gradient_cce)

    def test_compiled_transformer_cpu_gpu_parity(self):
        import mlx.core as mx

        if not mx.is_available(mx.gpu):
            self.skipTest("MLX GPU unavailable")
        x = [[1, 1, 2], [2, 0, 1]]
        y = np.eye(4, dtype=np.float32)[[[1, 2, 0], [0, 1, 2]]]
        cpu, gpu = [
            self.transformer().backend(backend).optimizer(N.Optimizers.Adam())
            for backend in ("mlx_cpu", "mlx_gpu")
        ]
        for mask in (None, [[1, 1, 0], [0, 1, 1]], None):
            a = cpu.step(x, y, N.Gradients.gradient_cce, padding_mask=mask)
            b = gpu.step(x, y, N.Gradients.gradient_cce, padding_mask=mask)
            self.assert_close(a, b)
            self.compare_parameters(cpu, gpu)

    def test_matrix_views_and_backend_conversion(self):
        m = N("mlx_cpu", seed=3).dense(2, N.Activations.sigmoid, bias=50)
        neuron = m.perceptrons[0][0]
        neuron["w"] = m._array([1, 2])
        self.assert_close(m.layers[0]["w"][:, 0], [1, 2])
        m.step([[0, 0]], [[0, 1]], N.Gradients.gradient_bce)
        self.assert_close(neuron["b"], 49.95)
        for backend in ("numpy", "python", "mlx_cpu"):
            m.backend(backend)
            self.assert_close(m.perceptrons[0][0]["w"], [1, 2])
            self.assert_close(m.perceptrons[0][0]["b"], 49.95)

    def test_step_dropout_and_custom_fallback(self):
        for activation in (N.Activations.linear, lambda x: x):
            a, b = [
                N("mlx_cpu", seed=7)
                .dense(2, activation, N.Derivations.deriv_linear)
                .dropout(0.5)
                for _ in range(2)
            ]
            x, y = [[1, 2], [3, 4]], [[1, 0], [0, 1]]
            for _ in range(2):
                expected = a.forward(x)
                a.backward(y, N.Gradients.gradient_mse)
                self.assert_close(b.step(x, y, N.Gradients.gradient_mse), expected)
                self.compare_parameters(a, b)

    def test_dropout_seed_eval_and_device(self):
        import mlx.core as mx

        a = N(backend="mlx_cpu", seed=42).fit([[1] * 16]).dropout(0.5)
        b = N(backend=N.Backends.MLX_CPU, seed=42).fit([[1] * 16]).dropout(0.5)
        first = a.forward([[1] * 16])
        self.assert_close(first, b.forward([[1] * 16]))
        self.assertTrue(set(N.Math.flatten(first)).issubset({0.0, 2.0}))
        self.assertFalse(np.array_equal(first, a.forward([[1] * 16])))
        a.eval()
        self.assert_close(a.forward([[1] * 16]), [[1] * 16])
        self.assertIsInstance(a.forward([[1] * 16], training=True), mx.array)
        # Initialization uses the same model-local stream as dropout.
        c = N(backend="mlx_cpu", seed=7).embedding(4, 4)
        d = N(backend="mlx_cpu", seed=7).embedding(4, 4)
        self.assert_close(c.layers[0]["weights"], d.layers[0]["weights"], atol=0)
        c.backend("numpy")
        self.assertIsNone(c.device)
        self.assertFalse(hasattr(c, "output"))
        c.backend("mlx_cpu")
        self.assertIsInstance(c.forward([[0, 1]]), mx.array)

    def test_dropout_backward_reuses_forward_mask(self):
        m = N(backend="mlx_cpu", seed=11).dense(1, N.Activations.linear).dropout(0.5)
        neuron = m.perceptrons[0][0]
        neuron["w"] = m._array([0.3, -0.2])
        x = [[1, 2], [3, 4]]
        prediction = np.asarray(m.forward(x))
        mask = np.asarray(m._caches[1]["mask"])
        before = np.asarray(neuron["w"])
        delta = prediction * mask  # MSE has 2/N = 1 for two scalar outputs.
        expected = before - 0.1 * (np.asarray(x).T @ delta).ravel()
        m.backward([[0], [0]], N.Gradients.gradient_mse, learning_rate=0.1)
        self.assert_close(neuron["w"], expected)

    def test_standalone_attention_shapes_and_all_masked_rows(self):
        for multi in (False, True):
            m = N(backend="mlx_cpu", seed=0)
            if multi:
                m.multihead_attention(2, embedding_size=4)
            else:
                m.attention(key_size=3, embedding_size=4)
            x = [[1, 2, 3, 4], [2, 3, 4, 5]]
            for data, mask in ((x, [0, 0]), ([x, x], [[0, 0], [1, 0]])):
                prediction = m.forward(data, padding_mask=mask)
                self.assertTrue(N.Math.finite(prediction))
                self.assert_close(
                    prediction if prediction.ndim == 2 else prediction[0],
                    np.zeros((2, 4)),
                )
                m.backward(
                    np.zeros(prediction.shape).tolist(), N.Gradients.gradient_mse
                )
            original = m.forward(x, padding_mask=[1, 0])
            self.assert_close(
                original, m.forward([x[0], [100, 200, 300, 400]], padding_mask=[1, 0])
            )

    def test_backend_selection_and_unavailable_accelerators(self):
        import mlx.core as mx

        for seed in (-1, True, 2**32):
            with self.assertRaisesRegex(ValueError, "seed"):
                N(backend="mlx_cpu", seed=seed)
        for backend in ("mlx", "mlx_invalid", "metal", "gpu"):
            with self.assertRaises(ValueError):
                N(backend=backend)
        with patch.object(mx, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "mlx_gpu"):
                N(backend="mlx_gpu")
            model = N(backend="python").dense(1, N.Activations.sigmoid)
            with self.assertRaisesRegex(ValueError, "unavailable"):
                model.backend("mlx_gpu")
            self.assertEqual(model._backend, N.Backends.PYTHON)
        default = mx.default_device()
        for backend, device in (("mlx_cpu", mx.cpu), ("mlx_gpu", mx.gpu)):
            if not mx.is_available(device):
                continue
            m = N(backend=backend, seed=0).dense(1, N.Activations.sigmoid)
            self.assertEqual(m.device, device)
            prediction = m.step([[0, 1]], [[1]], N.Gradients.gradient_bce)
            self.assertIsInstance(prediction, mx.array)
            self.assertTrue(N.Math.finite(prediction))
            self.assertEqual(mx.default_device(), default)


if __name__ == "__main__":
    unittest.main()
