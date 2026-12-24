import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lib.neurality import Neurality as N


class SpatialTests(unittest.TestCase):
    def test_windows(self):
        x = np.arange(1, 10).reshape(1, 3, 3, 1)
        for backend in ("python", "numpy"):
            conv = (
                N(backend)
                .fit(x)
                .conv2d(1, 2, initialization=lambda *_: [1, 2, 3, 4], bias=1)
            )
            np.testing.assert_equal(
                np.asarray(conv.forward(x)).reshape(2, 2), [[38, 48], [68, 78]]
            )
            pool = N(backend).fit(-x).max_pooling2d(padding="same")
            np.testing.assert_equal(
                np.asarray(pool.forward(-x)).reshape(2, 2), [[-1, -3], [-7, -9]]
            )
            avg = N(backend).fit(x).average_pooling2d(padding="same")
            np.testing.assert_equal(
                np.asarray(avg.forward(x)).reshape(2, 2), [[3, 4.5], [7.5, 9]]
            )
            dilated = (
                N(backend)
                .fit(x)
                .conv2d(
                    1,
                    2,
                    dilation_rate=2,
                    use_bias=False,
                    initialization=lambda *_: [1] * 4,
                )
            )
            self.assertEqual(float(dilated.forward(x)[0][0][0][0]), 20)

    def test_gradients(self):
        x = np.random.default_rng(42).normal(size=(2, 4, 5, 2))
        model = N().fit(x).conv2d(2, 1, initialization=lambda *_: [0.1, 0.3])
        model.conv2d(
            2,
            (2, 3),
            groups=2,
            padding="same",
            activation_function=N.Activations.tanh,
            initialization=lambda n, _: [0.2] * n,
            kernel_regularizer=N.Regularizers.l2(0.05),
            bias_regularizer=N.Regularizers.l2(0.2),
            bias=0.25,
            activity_regularizer=N.Regularizers.l2(0.01),
        )
        model.max_pooling2d(2, strides=1).average_pooling2d(2, padding="same").flatten()
        y = np.zeros_like(model.forward(x))

        def loss():
            return N.Loss.loss_mse(model.forward(x), y) + model.regularization_loss()

        expected = []
        for layer in model.layers[:2]:
            for field in ("w", "b"):
                tensor = layer[field]
                grad = np.zeros_like(tensor)
                for idx in np.ndindex(tensor.shape):
                    v = tensor[idx]
                    tensor[idx] = v + 1e-5
                    plus = loss()
                    tensor[idx] = v - 1e-5
                    grad[idx] = (plus - loss()) / 2e-5
                    tensor[idx] = v
                expected.append((layer, field, tensor - 0.1 * grad))
        model.step(x, y, N.Gradients.gradient_mse, learning_rate=0.1)
        for layer, field, value in expected:
            np.testing.assert_allclose(layer[field], value, atol=1e-8)

    def test_training_parity_and_save(self):
        backends = ["numpy", "python"]
        if importlib.util.find_spec("mlx"):
            mx = N.Math.mlx()
            backends.append("mlx_cpu")
            if mx.is_available(mx.gpu):
                backends.append("mlx_gpu")
        x = np.random.default_rng(12).normal(size=(3, 2, 5, 6))
        y = [[1, 0], [0, 1], [0, 1]]
        fmt = "channels_first"
        for backend in backends:
            with self.subTest(
                backend=backend
            ), tempfile.TemporaryDirectory() as directory:
                m = N(backend).fit(x, y)
                m.conv2d(
                    4,
                    (2, 3),
                    strides=(1, 2),
                    groups=2,
                    padding="same",
                    data_format=fmt,
                    activation_function=N.Activations.relu,
                    bias=0.1,
                    kernel_regularizer=N.Regularizers.l2(0.01),
                    initialization=lambda n, _: [0.2] * n,
                )
                m.max_pooling2d(2, strides=1, data_format=fmt)
                m.average_pooling2d(2, padding="same", data_format=fmt).flatten()
                m.dense(2, N.Activations.softmax, initialization=lambda n, _: [0.1] * n)
                m.optimizer(N.Optimizers.Adam(learning_rate=0.01))
                for _ in range(3):
                    m.step(x, y, N.Gradients.gradient_cce)
                prediction = N.Math.tolist(m.forward(x))
                self.assertLess(N.Loss.loss_cce(prediction, y), np.log(2))
                kernel = np.asarray(N.Math.tolist(m.layers[0]["w"]))
                self.assertFalse(np.allclose(kernel, 0.2))
                if backend == "numpy":
                    reference = prediction
                    reference_kernel = kernel
                np.testing.assert_allclose(kernel, reference_kernel, atol=1e-5)
                np.testing.assert_allclose(prediction, reference, atol=1e-5)
                path = Path(directory) / "cnn.json"
                m.save(path)
                loaded = N.load(path, backend="python").backend("numpy")
                np.testing.assert_allclose(loaded.forward(x), prediction, atol=1e-5)
                self.assertAlmostEqual(
                    loaded.regularization_loss(), m.regularization_loss(), places=5
                )

    def test_stacked_convolutions_and_variable_batch(self):
        x = np.random.default_rng(3).normal(size=(2, 6, 5, 2))
        models = []
        for backend in ("numpy", "python"):
            model = N(backend).fit(x)
            model.conv2d(
                3,
                2,
                padding="same",
                activation_function=N.Activations.tanh,
                initialization=lambda n, _: [0.15] * n,
            )
            model.conv2d(
                2,
                2,
                dilation_rate=2,
                use_bias=False,
                initialization=lambda n, _: [0.1] * n,
            )
            model.max_pooling2d(2, strides=1).flatten()
            self.assertEqual(N.Math.shape(model.forward(x[:1])), (1, 12))
            model.step(x, np.zeros((2, 12)), N.Gradients.gradient_mse)
            self.assertFalse(np.allclose(model.layers[0]["w"], 0.15))
            models.append(model)
        np.testing.assert_allclose(
            models[0].forward(x), models[1].forward(x), atol=1e-10
        )

    def test_validation_and_constraints(self):
        x = np.ones((1, 2, 2, 1))
        m = N().fit(x)
        for args in (
            dict(groups=2),
            dict(padding="bad"),
            dict(strides=2, dilation_rate=2),
            dict(use_bias=False, bias_regularizer=N.Regularizers.l2()),
        ):
            with self.assertRaises(ValueError):
                m.conv2d(2, 1, **args)
        with self.assertRaises(ValueError):
            m.max_pooling2d(3)
        with self.assertRaises(ValueError):
            N().conv2d(1, 1)
        m.conv2d(
            1,
            1,
            kernel_constraint=lambda w: np.maximum(w, 0),
            initialization=lambda *_: [-1],
        )
        m.step(x, np.zeros_like(x), N.Gradients.gradient_mse)
        self.assertEqual(m.layers[0]["w"].item(), 0)
        with self.assertRaises(ValueError):
            m.forward(np.ones((1, 3, 3, 1)))
