import unittest

from lib.neurality import Neurality as N


class OptimizerTests(unittest.TestCase):
    def test_reusing_optimizer_keeps_training_state_independent(self):
        for backend in (N.Backends.PYTHON, N.Backends.NUMPY):
            for kind in (
                N.Optimizers.Adam,
                N.Optimizers.Momentum,
                N.Optimizers.RMSprop,
            ):
                with self.subTest(backend=backend, optimizer=kind):
                    optimizer = kind(learning_rate=0.02)
                    first, second = [
                        N(backend)
                        .dense(
                            1,
                            N.Activations.linear,
                            initialization=lambda n, _: [0.0] * n,
                        )
                        .optimizer(optimizer)
                        for _ in range(2)
                    ]
                    first.forward([[1, 1]])
                    first.backward([[1]], N.Gradients.gradient_mse)
                    second.forward([[1, 1]])
                    second.backward([[0]], N.Gradients.gradient_mse)
                    self.assertEqual(second.forward([[1, 1]])[0][0], 0.0)
                    self.assertEqual(optimizer.state, {})
                    second.optimizer(optimizer)
                    self.assertTrue(first._optimizer.state)
                    self.assertEqual(first._optimizer.steps, 1)
                    self.assertEqual(second._optimizer.steps, 0)
                    self.assertEqual(second._optimizer.state, {})
