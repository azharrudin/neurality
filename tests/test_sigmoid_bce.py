import unittest

from lib.neurality import Neurality as N


class SigmoidBCETests(unittest.TestCase):
    def test_saturated_wrong_predictions_still_update(self):
        for backend in (N.Backends.PYTHON, N.Backends.NUMPY):
            for bias, target, expected in ((50, 0, 49.9), (-50, 1, -49.9)):
                with self.subTest(backend=backend, bias=bias):
                    model = N(backend).dense(1, N.Activations.sigmoid, bias=bias)
                    model.forward([[0, 0]])
                    model.backward(
                        [[target]], N.Gradients.gradient_bce, learning_rate=0.1
                    )
                    self.assertAlmostEqual(model.perceptrons[0][0]["b"], expected)

    def test_mean_over_batch_and_output_units(self):
        for backend in (N.Backends.PYTHON, N.Backends.NUMPY):
            with self.subTest(backend=backend):
                model = N(backend).dense(
                    2, N.Activations.sigmoid, initialization=lambda n, _: [0.0] * n
                )
                model.forward([[1, 0], [0, 1]])
                model.backward(
                    [[0, 1], [1, 1]], N.Gradients.gradient_bce, learning_rate=1
                )
                first, second = model.perceptrons[0]
                self.assertEqual(N.Math.tolist(first["w"]), [-0.125, 0.125])
                self.assertEqual(second["b"], 0.25)
