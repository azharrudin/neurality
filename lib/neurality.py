from collections.abc import Mapping
from copy import copy
from dataclasses import asdict, dataclass
from functools import wraps
import json
import math
import random
from enum import Enum


def _window_pair(value, name):
    if type(value) is int:
        value = (value, value)
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(n) is not int or n <= 0 for n in value)):
        raise ValueError(f"{name} must be a positive integer or a pair of positive integers")
    return tuple(value)


def _window_axis(size, kernel, stride, dilation, padding):
    span = 1 + (kernel - 1) * dilation
    if padding == "same":
        length = (size + stride - 1) // stride
        extra = max(0, (length - 1) * stride + span - size)
        return length, (extra // 2, extra - extra // 2)
    if size < span:
        raise ValueError("window exceeds the input with valid padding")
    return (size - span) // stride + 1, (0, 0)


def _on_device(method):
    @wraps(method)
    def run(self, *args, **kwargs):
        if self.device is None:
            return method(self, *args, **kwargs)
        with self.Math.mlx().stream(self.device):
            return method(self, *args, **kwargs)
    return run


class Neurality:
    class Backends(Enum):
        PYTHON = "python"
        NUMPY = "numpy"
        MLX_CPU = "mlx_cpu"
        MLX_GPU = "mlx_gpu"

        @property
        def is_mlx(self):
            return self in (type(self).MLX_CPU, type(self).MLX_GPU)

    backends = Backends
    _default_backend = Backends.NUMPY

    class Math:
        @staticmethod
        def numpy():
            try:
                import numpy
            except ImportError as error:
                raise ImportError("NumPy is required for the NUMPY backend; select Backends.PYTHON instead") from error
            return numpy

        @staticmethod
        def is_numpy(value):
            return type(value).__module__.split(".")[0] == "numpy"

        @staticmethod
        def mlx():
            try:
                import mlx.core as mlx
            except ImportError as error:
                raise ImportError("MLX is required for the MLX backend; install mlx or select another backend") from error
            return mlx

        @staticmethod
        def is_mlx(value):
            # Avoid importing optional dependencies when using Python or NumPy.
            return type(value).__module__.split(".")[0] == "mlx"

        @staticmethod
        def is_array(value):
            return Neurality.Math.is_numpy(value) or Neurality.Math.is_mlx(value)

        @staticmethod
        def namespace(value):
            if Neurality.Math.is_mlx(value):
                return Neurality.Math.mlx()
            return Neurality.Math.numpy()

        @staticmethod
        def backend_of(value):
            if Neurality.Math.is_mlx(value):
                # Unified memory arrays can be used on either device.
                mx = Neurality.Math.mlx()
                return Neurality.Backends.MLX_CPU if mx.default_device().type == mx.cpu else Neurality.Backends.MLX_GPU
            return Neurality.Backends.NUMPY if Neurality.Math.is_numpy(value) else Neurality.Backends.PYTHON

        @staticmethod
        def tolist(value):
            if hasattr(value, "to_numpy"):
                value = value.to_numpy()
            if hasattr(value, "tolist"):
                value = value.tolist()
            if isinstance(value, (list, tuple)):
                return [Neurality.Math.tolist(item) for item in value]
            return float(value)

        @staticmethod
        def shape(value):
            if hasattr(value, "shape"):
                return tuple(value.shape)
            if not isinstance(value, (list, tuple)):
                return ()
            if not value:
                return (0,)
            shape = Neurality.Math.shape(value[0])
            if any(Neurality.Math.shape(item) != shape for item in value):
                raise ValueError("Array rows must have consistent dimensions")
            return (len(value),) + shape

        @staticmethod
        def array(value, backend=None):
            backend = Neurality.Backends(Neurality._default_backend if backend is None else backend)
            if backend is Neurality.Backends.NUMPY:
                return Neurality.Math.numpy().array(value, dtype=float, copy=True)
            if backend.is_mlx:
                mlx = Neurality.Math.mlx()
                device = Neurality._resolve_device(backend)
                with mlx.stream(device):
                    return mlx.array(value, dtype=mlx.float32)
            value = Neurality.Math.tolist(value)
            Neurality.Math.shape(value)
            return value

        @staticmethod
        def reshape(value, shape):
            if math.prod(shape) != math.prod(Neurality.Math.shape(value)):
                raise ValueError("Cannot reshape data to the requested shape")
            if Neurality.Math.is_array(value):
                return value.reshape(shape) if Neurality.Math.is_mlx(value) else value.reshape(shape).copy()
            values = iter(Neurality.Math.flatten(value))
            def build(dimensions):
                if not dimensions:
                    return next(values)
                return [build(dimensions[1:]) for _ in range(dimensions[0])]
            return build(tuple(shape))

        @staticmethod
        def rows(value):
            shape = Neurality.Math.shape(value)
            if len(shape) < 2 or not all(shape):
                raise ValueError("Expected a non-empty matrix or batch of matrices")
            return Neurality.Math.reshape(value, (math.prod(shape[:-1]), shape[-1]))

        @staticmethod
        def flatten(value):
            value = Neurality.Math.tolist(value)
            if isinstance(value, list):
                return [x for item in value for x in Neurality.Math.flatten(item)]
            return [value]

        @staticmethod
        def finite(value):
            if Neurality.Math.is_array(value):
                return bool(Neurality.Math.namespace(value).isfinite(value).all())
            return all(math.isfinite(x) for x in Neurality.Math.flatten(value))

        @staticmethod
        def unary(value, function, numpy_function=None):
            if Neurality.Math.is_array(value):
                np = Neurality.Math.namespace(value)
                if numpy_function is not None:
                    return numpy_function(np, value)
                result = [function(x) for x in value.reshape(-1)]
                return np.asarray(result, dtype=value.dtype if Neurality.Math.is_mlx(value) else float).reshape(value.shape)
            if isinstance(value, (list, tuple)):
                return [Neurality.Math.unary(item, function) for item in value]
            return function(float(value))

        @staticmethod
        def binary(a, b, function):
            if Neurality.Math.is_array(a) or Neurality.Math.is_array(b):
                xp = Neurality.Math.namespace(b if Neurality.Math.is_mlx(b) else (a if Neurality.Math.is_array(a) else b))
                return function(xp.asarray(a), xp.asarray(b))
            a_list, b_list = isinstance(a, (list, tuple)), isinstance(b, (list, tuple))
            if a_list and b_list:
                if Neurality.Math.shape(a) != Neurality.Math.shape(b):
                    raise ValueError("Elementwise operands must have the same shape")
                return [Neurality.Math.binary(x, y, function) for x, y in zip(a, b)]
            if a_list:
                return [Neurality.Math.binary(x, b, function) for x in a]
            if b_list:
                return [Neurality.Math.binary(a, y, function) for y in b]
            return function(a, b)

        @staticmethod
        def add(a, b):
            return Neurality.Math.binary(a, b, lambda x, y: x + y)

        @staticmethod
        def sub(a, b):
            return Neurality.Math.binary(a, b, lambda x, y: x - y)

        @staticmethod
        def mul(a, b):
            return Neurality.Math.binary(a, b, lambda x, y: x * y)

        @staticmethod
        def div(a, b):
            return Neurality.Math.binary(a, b, lambda x, y: x / y)

        @staticmethod
        def square(a):
            return Neurality.Math.mul(a, a)

        @staticmethod
        def sqrt(a):
            return Neurality.Math.unary(a, math.sqrt, lambda np, x: np.sqrt(x))

        @staticmethod
        def transpose(a):
            if len(Neurality.Math.shape(a)) != 2:
                raise ValueError("transpose requires a matrix")
            if Neurality.Math.is_array(a):
                return a.T if Neurality.Math.is_mlx(a) else a.T.copy()
            return [list(column) for column in zip(*a)]

        @staticmethod
        def matmul(a, b):
            sa, sb = Neurality.Math.shape(a), Neurality.Math.shape(b)
            if len(sa) != 2 or len(sb) != 2 or sa[1] != sb[0]:
                raise ValueError("Incompatible matrix multiplication shapes")
            if Neurality.Math.is_array(a) or Neurality.Math.is_array(b):
                xp = Neurality.Math.namespace(b if Neurality.Math.is_mlx(b) else (a if Neurality.Math.is_array(a) else b))
                return xp.asarray(a) @ xp.asarray(b)
            columns = Neurality.Math.transpose(b)
            return [[sum(x * y for x, y in zip(row, column)) for column in columns] for row in a]

        @staticmethod
        def column(a, index):
            if Neurality.Math.is_array(a):
                return a[:, index] if Neurality.Math.is_mlx(a) else a[:, index].copy()
            return [row[index] for row in a]

        @staticmethod
        def stack_columns(columns):
            if any(Neurality.Math.is_array(column) for column in columns):
                xp = Neurality.Math.namespace(next(c for c in columns if Neurality.Math.is_array(c)))
                return xp.stack(columns, axis=1)
            return Neurality.Math.transpose(columns)

        @staticmethod
        def add_bias(a, bias):
            if Neurality.Math.is_array(a):
                if Neurality.Math.is_mlx(a):
                    mx = Neurality.Math.mlx()
                    bias = mx.stack([mx.array(v) for v in bias]) if isinstance(bias, list) else bias
                    return a + bias
                return a + Neurality.Math.numpy().asarray(bias)
            return [Neurality.Math.add(row, bias) for row in a]

        @staticmethod
        def mean(a):
            if Neurality.Math.is_array(a):
                if not a.size:
                    raise ValueError("Cannot average an empty array")
                return float(a.mean())
            values = Neurality.Math.flatten(a)
            if not values:
                raise ValueError("Cannot average an empty array")
            return sum(values) / len(values)

        @staticmethod
        def randn(size, scale=1.0):
            if Neurality._default_backend is Neurality.Backends.NUMPY:
                return Neurality.Math.numpy().random.randn(size) * scale
            if Neurality._default_backend.is_mlx:
                mlx = Neurality.Math.mlx()
                with mlx.stream(Neurality._resolve_device(Neurality._default_backend)):
                    return mlx.random.normal((size,)) * scale
            return [random.gauss(0, scale) for _ in range(size)]

        @staticmethod
        def rand(shape, backend=None):
            backend = Neurality._default_backend if backend is None else backend
            shape = tuple(shape)
            if backend is Neurality.Backends.NUMPY:
                return Neurality.Math.numpy().random.rand(*shape)
            if backend.is_mlx:
                mlx = Neurality.Math.mlx()
                with mlx.stream(Neurality._resolve_device(backend)):
                    return mlx.random.uniform(shape=shape)

            def build(dimensions):
                if not dimensions:
                    return random.random()
                return [build(dimensions[1:]) for _ in range(dimensions[0])]
            return build(shape)

    class Optimizers:
        class SGD:
            def __init__(self, learning_rate=0.01):
                if not math.isfinite(learning_rate) or learning_rate <= 0:
                    raise ValueError("learning_rate must be positive and finite")
                self.learning_rate = float(learning_rate)
                self.state = {}
                self.steps = 0

            def reset(self):
                self.state.clear()
                self.steps = 0

            def step(self, parameters, learning_rate=None):
                rate = self.learning_rate if learning_rate is None else learning_rate
                if not math.isfinite(rate) or rate <= 0:
                    raise ValueError("learning_rate must be positive and finite")
                self.steps += 1
                for key, neuron, field, gradient in parameters:
                    neuron[field] = Neurality.Math.sub(neuron[field], Neurality.Math.mul(rate, self._direction(key, gradient)))

            def _direction(self, key, gradient):
                return gradient

        class Momentum(SGD):
            def __init__(self, learning_rate=0.01, momentum=0.9):
                super().__init__(learning_rate)
                if not 0 <= momentum < 1:
                    raise ValueError("momentum must be in [0, 1)")
                self.momentum = momentum

            def _direction(self, key, gradient):
                velocity = Neurality.Math.add(Neurality.Math.mul(self.momentum, self.state.get(key, 0)), gradient)
                self.state[key] = velocity
                return velocity

        class RMSprop(SGD):
            def __init__(self, learning_rate=0.001, rho=0.9, epsilon=1e-8):
                super().__init__(learning_rate)
                if not 0 <= rho < 1:
                    raise ValueError("rho must be in [0, 1)")
                if not math.isfinite(epsilon) or epsilon <= 0:
                    raise ValueError("epsilon must be positive and finite")
                self.rho = rho
                self.epsilon = epsilon

            def _direction(self, key, gradient):
                square = Neurality.Math.add(Neurality.Math.mul(self.rho, self.state.get(key, 0)), Neurality.Math.mul(1 - self.rho, Neurality.Math.square(gradient)))
                self.state[key] = square
                return Neurality.Math.div(gradient, Neurality.Math.add(Neurality.Math.sqrt(square), self.epsilon))

        class Adam(SGD):
            def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999,
                         epsilon=1e-8):
                super().__init__(learning_rate)
                if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
                    raise ValueError("beta1 and beta2 must be in [0, 1)")
                if not math.isfinite(epsilon) or epsilon <= 0:
                    raise ValueError("epsilon must be positive and finite")
                self.beta1 = beta1
                self.beta2 = beta2
                self.epsilon = epsilon

            def _direction(self, key, gradient):
                first, second = self.state.get(key, (0, 0))
                first = Neurality.Math.add(Neurality.Math.mul(self.beta1, first), Neurality.Math.mul(1 - self.beta1, gradient))
                second = Neurality.Math.add(Neurality.Math.mul(self.beta2, second), Neurality.Math.mul(1 - self.beta2, Neurality.Math.square(gradient)))
                self.state[key] = (first, second)
                corrected_first = Neurality.Math.div(first, 1 - self.beta1 ** self.steps)
                corrected_second = Neurality.Math.div(second, 1 - self.beta2 ** self.steps)
                return Neurality.Math.div(corrected_first, Neurality.Math.add(Neurality.Math.sqrt(corrected_second), self.epsilon))

    class Loss:
        @staticmethod
        def loss_mse(a, target):
            return Neurality.Math.mean(Neurality.Math.square(Neurality.Math.sub(a, target)))

        @staticmethod
        def loss_bce(a, target):
            if Neurality.Math.is_array(a):
                np = Neurality.Math.namespace(a)
                epsilon = max(1e-8, float(np.finfo(a.dtype).eps))
                a = np.clip(a, epsilon, 1 - epsilon)
                target = np.asarray(target)
                return float(-np.mean(target * np.log(a) + (1 - target) * np.log(1 - a)))
            def term(p, t):
                p = min(max(p, 1e-8), 1 - 1e-8)
                return -(t * math.log(p) + (1 - t) * math.log(1 - p))
            return Neurality.Math.mean(Neurality.Math.binary(a, Neurality.Math.tolist(target), term))

        @staticmethod
        def loss_cce(a, target):
            a = Neurality.Math.rows(a)
            target = Neurality.Math.rows(target)
            if Neurality.Math.is_array(a):
                np = Neurality.Math.namespace(a)
                return float(-np.mean(np.sum(np.asarray(target) * np.log(np.clip(a, 1e-8, 1.0)), axis=1)))
            a, target = Neurality.Math.tolist(a), Neurality.Math.tolist(target)
            terms = Neurality.Math.binary(a, target, lambda p, t: -t * math.log(min(max(p, 1e-8), 1.0)))
            return sum(Neurality.Math.flatten(terms)) / len(a)

    class Gradients:
        @staticmethod
        def gradient_mse(a, target):
            size = a.size if Neurality.Math.is_array(a) else len(Neurality.Math.flatten(a))
            return Neurality.Math.mul(2 / size, Neurality.Math.sub(a, target))

        @staticmethod
        def gradient_bce(a, target):
            if Neurality.Math.is_array(a):
                np = Neurality.Math.namespace(a)
                epsilon = max(1e-8, float(np.finfo(a.dtype).eps))
                a = np.clip(a, epsilon, 1 - epsilon)
                target = np.asarray(target)
                return (-target / a + (1 - target) / (1 - a)) / a.size
            backend = Neurality.Math.backend_of(a)
            size = len(Neurality.Math.flatten(a))
            def term(p, t):
                p = min(max(p, 1e-8), 1 - 1e-8)
                return (-t / p + (1 - t) / (1 - p)) / size
            return Neurality.Math.array(Neurality.Math.binary(Neurality.Math.tolist(a), Neurality.Math.tolist(target), term), backend)

        @staticmethod
        def gradient_cce(a, target):
            shape = Neurality.Math.shape(a)
            if len(shape) > 2:
                result = Neurality.Gradients.gradient_cce(Neurality.Math.rows(a), Neurality.Math.rows(target))
                return Neurality.Math.reshape(result, shape)
            if Neurality.Math.is_array(a):
                np = Neurality.Math.namespace(a)
                return -np.asarray(target) / np.clip(a, 1e-8, 1.0) / len(a)
            backend = Neurality.Math.backend_of(a)
            result = Neurality.Math.binary(Neurality.Math.tolist(a), Neurality.Math.tolist(target), lambda p, t: -t / min(max(p, 1e-8), 1.0) / len(a))
            return Neurality.Math.array(result, backend)

    class Activations:
        @staticmethod
        def gelu(x):
            """GELU using the tanh approximation used by GPT-1."""
            scale = math.sqrt(2 / math.pi)
            return Neurality.Math.unary(
                x,
                lambda v: 0.5 * v * (1 + math.tanh(scale * (v + 0.044715 * v ** 3))),
                lambda np, a: 0.5 * a * (1 + np.tanh(scale * (a + 0.044715 * a ** 3))),
            )

        @staticmethod
        def relu(x):
            return Neurality.Math.unary(x, lambda v: max(0, v), lambda np, a: np.maximum(0, a))

        @staticmethod
        def sigmoid(x):
            if Neurality.Math.is_array(x):
                np = Neurality.Math.namespace(x)
                e = np.exp(-np.abs(x))
                return np.where(x >= 0, 1 / (1 + e), e / (1 + e))
            def activate(v):
                e = math.exp(-abs(v))
                return 1 / (1 + e) if v >= 0 else e / (1 + e)
            return Neurality.Math.unary(x, activate)

        @staticmethod
        def tanh(x):
            return Neurality.Math.unary(x, math.tanh, lambda np, a: np.tanh(a))

        @staticmethod
        def linear(x):
            return Neurality.Math.array(x, Neurality.Math.backend_of(x))

        @staticmethod
        def leaky_relu(x):
            return Neurality.Math.unary(x, lambda v: v if v > 0 else 0.01 * v, lambda np, a: np.where(a > 0, a, 0.01 * a))

        @staticmethod
        def softmax(x):
            if len(Neurality.Math.shape(x)) != 2:
                raise ValueError("softmax requires a matrix")
            if Neurality.Math.is_array(x):
                np = Neurality.Math.namespace(x)
                values = np.exp(x - x.max(axis=1, keepdims=True))
                return values / values.sum(axis=1, keepdims=True)
            output = []
            for row in Neurality.Math.tolist(x):
                high = max(row)
                values = [math.exp(v - high) for v in row]
                total = sum(values)
                output.append([v / total for v in values])
            return output

        loss_cce = staticmethod(lambda a, target: Neurality.Loss.loss_cce(a, target))

    class Derivations:
        @staticmethod
        def deriv_gelu(x):
            scale = math.sqrt(2 / math.pi)
            def derivative(v):
                t = math.tanh(scale * (v + 0.044715 * v ** 3))
                return 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * scale * (1 + 3 * 0.044715 * v * v)
            def numpy_derivative(np, a):
                t = np.tanh(scale * (a + 0.044715 * a ** 3))
                return 0.5 * (1 + t) + 0.5 * a * (1 - t * t) * scale * (1 + 3 * 0.044715 * a * a)
            return Neurality.Math.unary(x, derivative, numpy_derivative)

        @staticmethod
        def deriv_tanh(x):
            return Neurality.Math.unary(x, lambda v: 1 - math.tanh(v) ** 2, lambda np, a: 1 - np.tanh(a) ** 2)

        @staticmethod
        def deriv_linear(x):
            return Neurality.Math.unary(x, lambda v: 1.0, lambda np, a: np.ones_like(a))

        @staticmethod
        def deriv_leaky_relu(x):
            return Neurality.Math.unary(x, lambda v: 1.0 if v > 0 else 0.01, lambda np, a: np.where(a > 0, np.ones_like(a), np.full_like(a, 0.01)))

        @staticmethod
        def deriv_softmax(x):
            backend = Neurality.Math.backend_of(x)
            a = Neurality.Math.tolist(Neurality.Activations.softmax(x))
            return Neurality.Math.array([[[p * ((1 if i == j else 0) - row[j]) for j in range(len(row))] for i, p in enumerate(row)] for row in a], backend)

        @staticmethod
        def deriv_sigmoid(x):
            a = Neurality.Activations.sigmoid(x)
            return Neurality.Math.mul(a, Neurality.Math.sub(1, a))

        @staticmethod
        def deriv_relu(x):
            return Neurality.Math.unary(x, lambda v: float(v > 0), lambda np, a: (a > 0).astype(a.dtype))

    _regularizer_names = ("kernel_regularizer", "bias_regularizer", "activity_regularizer")

    @dataclass(frozen=True)
    class _Regularizer:
        l1: float
        l2: float

        def __post_init__(self):
            for value in (self.l1, self.l2):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                    raise ValueError("regularization coefficients must be finite and nonnegative")

        def __call__(self, weights):
            if Neurality.Math.is_array(weights):
                xp = Neurality.Math.namespace(weights)
                return xp.sum(self.l1 * xp.abs(weights) + self.l2 * weights ** 2)
            return sum(self.l1 * abs(w) + self.l2 * w ** 2 for w in Neurality.Math.flatten(weights))

        def gradient(self, weights):
            return Neurality.Math.unary(
                weights,
                lambda w: self.l1 * ((w > 0) - (w < 0)) + 2 * self.l2 * w,
                lambda xp, w: self.l1 * xp.sign(w) + 2 * self.l2 * w,
            )

    class Regularizers:
        @staticmethod
        def l1(l1=0.01):
            return Neurality._Regularizer(l1, 0.0)

        @staticmethod
        def l2(l2=0.01):
            return Neurality._Regularizer(0.0, l2)

        @staticmethod
        def l1_l2(l1=0.01, l2=0.01):
            return Neurality._Regularizer(l1, l2)

    class Initializations:
        @staticmethod
        def kaiming(fan_in, fan_out):
            if fan_in <= 0 or fan_out <= 0:
                raise ValueError("fan_in and fan_out must be positive")
            return Neurality.Math.randn(fan_in, math.sqrt(2 / fan_in))

        @staticmethod
        def glorot(fan_in, fan_out):
            if fan_in <= 0 or fan_out <= 0:
                raise ValueError("fan_in and fan_out must be positive")
            return Neurality.Math.randn(fan_in, math.sqrt(2 / (fan_in + fan_out)))

    class MlxEngine:
        """Compile manual forward and reverse passes with explicit array state."""

        class Neuron(Mapping):
            """Expose a live column of a dense matrix through the existing neuron API."""
            def __init__(self, layer, index, metadata):
                self.layer = layer
                self.index = index
                self.metadata = metadata

            def __iter__(self):
                return iter(("w", "b", *self.metadata))

            def __len__(self):
                return 2 + len(self.metadata)

            def __getitem__(self, name):
                if name in ("w", "b"):
                    return self.layer[name][..., self.index]
                return self.metadata[name]

            def __setitem__(self, name, value):
                if name in ("w", "b"):
                    array = self.layer[name]
                    array[..., self.index] = value
                else:
                    self.metadata[name] = value
                    self.layer["custom"] = True

        @classmethod
        def pack(cls, layer, weights=None, bias=None):
            neurons = layer["neurons"]
            mx = Neurality.Math.mlx()
            if weights is None:
                weights = mx.stack([p["w"] for p in neurons], axis=1)
                bias = mx.array([p["b"] for p in neurons], dtype=weights.dtype)
            layer["w"], layer["b"] = weights, bias
            layer["custom"] = any(p["df"] is not neurons[0]["df"] for p in neurons)
            layer["neurons"] = [
                cls.Neuron(layer, j, {k: p[k] for k in ("id", "f", "df")})
                for j, p in enumerate(neurons)
            ]

        def __init__(self, model):
            self.model = model
            self.signature = None

        def prepare(self):
            model = self.model
            opt = model._optimizer
            if type(opt) not in (model.Optimizers.SGD, model.Optimizers.Momentum,
                                 model.Optimizers.Adam, model.Optimizers.RMSprop):
                return False
            specs, names = [], []
            activations, derivatives = model._model_functions()
            for layer in model.layers:
                if layer["type"] in model._spatial_types:
                    return False  # Image layers use eager device operations.
                if layer["type"] == "dense":
                    neuron = layer["neurons"][0]
                    f, df = neuron["f"], neuron["df"]
                    if (layer.get("custom") or f not in activations.values()
                            or df not in derivatives.values()):
                        return False
                    specs.append({"type": "dense", "f": f, "df": df,
                                  **{k: layer[k] for k in model._regularizer_names if k in layer}})
                    names.append(("w", "b"))
                else:
                    keys = model._parameter_names(layer)
                    names.append(keys)
                    specs.append({k: v for k, v in layer.items() if k not in keys})
            config = {k: v for k, v in vars(opt).items() if k not in ("state", "steps", "learning_rate")}
            signature = (specs, type(opt), config)
            if signature != self.signature:
                self.signature = signature
                self.names = names
                self._compile(specs, type(opt)(**config))
            return True

        def params(self):
            return tuple({k: layer[k] for k in keys}
                         for layer, keys in zip(self.model.layers, self.names))

        def _compile(self, specs, optimizer):
            model = self.model
            mlx = model.Math.mlx()
            A, D, G = model.Activations, model.Derivations, model.Gradients

            def forward(params, x, masks, key, training):
                inputs, caches, residuals = [], [], []
                for spec, p in zip(specs, params):
                    inputs.append(x)
                    kind = spec["type"]
                    cache = {}
                    if kind == "dense":
                        rows = x.reshape(-1, x.shape[-1])
                        z = rows @ p["w"] + p["b"]
                        y = z if spec["f"] is A.linear else spec["f"](z)
                        x = y.reshape(*x.shape[:-1], y.shape[-1])
                        cache = {"linear": z, "x": rows}
                        if "activity_regularizer" in spec:
                            cache["activity"] = x
                    elif kind == "residual_start":
                        residuals.append(x)
                    elif kind == "residual_end":
                        x = x + residuals.pop()
                    elif kind == "dropout":
                        cache["mask"] = None
                        if training and spec["rate"]:
                            key, subkey = mlx.random.split(key)
                            keep = 1 - spec["rate"]
                            mask = (mlx.random.uniform(shape=x.shape, dtype=x.dtype, key=subkey) < keep)
                            cache["mask"] = mask.astype(x.dtype) / keep
                            x = x * cache["mask"]
                    else:
                        x, cache = model._mlx_forward_layer({**spec, **p}, x, masks)
                    caches.append(cache)
                return x, inputs, caches, key

            def backward(params, inputs, caches, output, target, loss, state, steps, rate):
                rows = output.reshape(-1, output.shape[-1])
                target = target.reshape(rows.shape)
                last = specs[-1] if specs else {}
                sigmoid = (loss is G.gradient_bce and last.get("f") is A.sigmoid
                           and last["df"] is D.deriv_sigmoid)
                softmax = (loss is G.gradient_cce and last.get("f") is A.softmax
                           and last["df"] is D.deriv_softmax)
                if sigmoid:
                    grad = (rows - target) / rows.size
                elif softmax:
                    grad = (rows * target.sum(-1, keepdims=True) - target) / len(rows)
                else:
                    grad = target if loss is None else loss(rows, target)
                grad = grad.reshape(output.shape)
                residuals = []
                updated = list(params)
                # Only this local optimizer copy is mutated during tracing.
                opt = copy(optimizer)
                opt.state, opt.steps = dict(state), steps + 1
                for i in reversed(range(len(specs))):
                    spec, p, cache = specs[i], params[i], caches[i]
                    kind = spec["type"]
                    if kind == "dense":
                        slope = None
                        delta = grad.reshape(cache["linear"].shape)
                        if i == len(specs) - 1 and (sigmoid or softmax):
                            pass  # Fused loss already returned the logit gradient.
                        elif spec["f"] is A.softmax and spec["df"] is D.deriv_softmax:
                            prob = A.softmax(cache["linear"])
                            delta = prob * (delta - (prob * delta).sum(-1, keepdims=True))
                        else:
                            slope = spec["df"](cache["linear"])
                            delta = delta * slope
                        if "activity_regularizer" in spec:
                            delta = delta + model._activity_delta(spec, cache, slope)
                        grads = {"w": cache["x"].T @ delta, "b": delta.sum(0)}
                        if "bias_regularizer" in spec:
                            grads["b"] = grads["b"] + spec["bias_regularizer"].gradient(p["b"])
                        if "kernel_regularizer" in spec:
                            grads["w"] = grads["w"] + spec["kernel_regularizer"].gradient(p["w"])
                        grad = (delta @ p["w"].T).reshape(inputs[i].shape)
                    elif kind == "residual_end":
                        residuals.append(grad)
                        continue
                    elif kind == "residual_start":
                        grad = grad + residuals.pop()
                        continue
                    elif kind == "dropout":
                        if cache["mask"] is not None:
                            grad = grad * cache["mask"]
                        continue
                    else:
                        grad, grads = model._mlx_backward_layer({**spec, **p}, cache, grad)
                    updated[i] = {k: p[k] - rate * opt._direction((i, k), g)
                                  for k, g in grads.items()}
                return tuple(updated), opt.state

            def step(params, x, masks, key, target, loss, state, steps, rate):
                output, inputs, caches, key = forward(params, x, masks, key, True)
                updates = backward(params, inputs, caches, output, target, loss, state, steps, rate)
                return output, key, updates

            self.forward = forward
            self.backward = backward
            self._steps = {}
            self._step = step

        def step(self, params, x, masks, key, target, loss, state, steps, rate):
            # Keep Python callables out of the array tree passed to the compiler.
            if loss not in self._steps:
                def run(params, x, masks, key, target, state, steps, rate):
                    return self._step(params, x, masks, key, target, loss, state, steps, rate)
                self._steps[loss] = self.model.Math.mlx().compile(run)
            return self._steps[loss](params, x, masks, key, target, state, steps, rate)

        def optimizer_args(self, learning_rate):
            opt = self.model._optimizer
            rate = opt.learning_rate if learning_rate is None else learning_rate
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("learning_rate must be positive and finite")
            mx = self.model.Math.mlx()
            return opt.state, mx.array(opt.steps, dtype=mx.int32), mx.array(rate, dtype=mx.float32)

        def apply(self, updates, *outputs):
            params, state = updates
            # Materialize all roots together so the lazy graph ends at each update.
            self.model.Math.mlx().eval(params, state, self.model._mlx_key, *outputs)
            for layer, values in zip(self.model.layers, params):
                layer.update(values)
            self.model._optimizer.state = state
            self.model._optimizer.steps += 1

    def __init__(self, backend=None, *, seed=None):
        self._backend = self._default_backend if backend is None else self.Backends(backend)
        if self._backend is self.Backends.NUMPY:
            self.Math.numpy()
        self.device = self._resolve_device(self._backend)
        if seed is not None and (type(seed) is not int or not 0 <= seed < 2 ** 32):
            raise ValueError("seed must be an integer in [0, 2**32)")
        self._mlx_seed = seed
        self._mlx_key = None
        self.perceptrons = []
        self.layers = []
        self.INPUT_SIZE = 2
        self._input_shape = ()
        self.HIDDEN_LAYER = 3
        self.OUTPUT = 1
        self._optimizer = self.Optimizers.SGD(learning_rate=0.1)
        self.training = True
        self._mlx_engine = self.MlxEngine(self) if self._backend.is_mlx else None

    @staticmethod
    def _resolve_device(backend):
        if not backend.is_mlx:
            return None
        mx = Neurality.Math.mlx()
        if backend is Neurality.Backends.MLX_CPU:
            return mx.cpu
        if not mx.is_available(mx.gpu):
            raise ValueError("MLX backend 'mlx_gpu' is unavailable on this system")
        return mx.gpu

    def _array(self, value, backend=None):
        selected = self._backend if backend is None else backend
        return self.Math.array(value, selected)

    def _ensure_key(self):
        mlx = self.Math.mlx()
        if self._mlx_key is None:
            seed = random.getrandbits(32) if self._mlx_seed is None else self._mlx_seed
            self._mlx_key = mlx.random.key(seed)
        return self._mlx_key

    def _mlx_random(self, shape, normal=False):
        mlx = self.Math.mlx()
        self._mlx_key, key = mlx.random.split(self._ensure_key())
        generator = mlx.random.normal if normal else mlx.random.uniform
        return generator(shape=tuple(shape), dtype=mlx.float32, key=key)

    def train(self, mode=True):
        if type(mode) is not bool:
            raise ValueError("mode must be a boolean")
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def optimizer(self, optimizer):
        if not isinstance(optimizer, self.Optimizers.SGD):
            raise TypeError("optimizer must be a Neurality.Optimizers instance")
        self._optimizer = type(optimizer).__new__(type(optimizer))
        self._optimizer.__dict__ = optimizer.__dict__.copy()
        # Detach the shared dictionary before reset() clears it.
        self._optimizer.state = {}
        self._optimizer.reset()
        return self

    def backend(self, backend):
        selected = self.Backends(backend)
        if selected is self.Backends.NUMPY:
            self.Math.numpy()
        selected_device = self._resolve_device(selected)
        def convert(value):
            return self.Math.array(value, selected)
        self.perceptrons = []
        for layer in self.layers:
            if layer["type"] == "dense":
                neurons = [dict(p, w=convert(p["w"]), b=float(p["b"])) for p in layer["neurons"]]
                for key in ("w", "b", "custom"):
                    layer.pop(key, None)
                layer["neurons"] = neurons
                if selected.is_mlx:
                    with self.Math.mlx().stream(selected_device):
                        self.MlxEngine.pack(layer)
                self.perceptrons.append(layer["neurons"])
            else:
                for name in self._parameter_names(layer):
                    layer[name] = convert(layer[name])
        if hasattr(self, "data"):
            self.data = convert(self.data)
        if getattr(self, "target", None) is not None:
            self.target = convert(self.target)
        self._backend = selected
        self.device = selected_device
        self._mlx_engine = self.MlxEngine(self) if selected.is_mlx else None
        self._mlx_key = None
        self._optimizer.reset()
        for name in ("output", "layer_inputs", "layer_linear", "_caches"):
            self.__dict__.pop(name, None)
        return self

    def fit(self, data, target=None):
        data = self._array(data, self._backend)
        shape = self.Math.shape(data)
        if len(shape) not in (2, 3, 4) or not all(shape) or not self.Math.finite(data):
            raise ValueError("data must be a non-empty finite matrix, sequence batch or image batch")
        if any(l["type"] in self._spatial_types for l in self.layers) and shape[1:] != self._input_shape:
            raise ValueError("data must match the original sample shape")
        self._input_shape = shape[1:]
        self.INPUT_SIZE = shape[-1]
        self.data = data
        self.target = None if target is None else self._array(target, self._backend)
        return self

    @classmethod
    def _model_functions(cls):
        names = ("relu", "gelu", "sigmoid", "tanh", "linear", "leaky_relu", "softmax")
        return ({name: getattr(cls.Activations, name) for name in names},
                {f"deriv_{name}": getattr(cls.Derivations, f"deriv_{name}")
                 for name in names})

    @staticmethod
    def _parameter_names(layer):
        if layer["type"] == "conv2d":
            return ("w", "b") if "b" in layer else ("w",)
        if layer["type"] == "embedding":
            return ("weights",)
        if layer["type"] == "attention":
            return ("Wq", "Wk", "Wv")
        if layer["type"] == "multihead_attention":
            return ("Wq", "Wk", "Wv", "Wo")
        if layer["type"] == "positional_embedding":
            return ("weights",)
        if layer["type"] == "norm":
            return ("gamma", "beta")
        return ()

    def _feature_size(self):
        if not self.layers:
            return self.INPUT_SIZE
        layer = self.layers[-1]
        return len(layer["neurons"]) if layer["type"] == "dense" else layer["embedding_size"]

    @_on_device
    def _random_matrix(self, rows, columns, scale):
        if self._backend.is_mlx:
            return self._mlx_random((rows, columns), normal=True) * scale
        if self._backend is self.Backends.NUMPY:
            return self.Math.numpy().random.randn(rows, columns) * scale
        return [[random.gauss(0, scale) for _ in range(columns)] for _ in range(rows)]

    _spatial_types = ("conv2d", "max_pooling2d", "average_pooling2d", "flatten")

    def _sample_shape(self):
        """Infer per-sample dimensions, excluding the variable batch axis."""
        shape = self._input_shape
        for layer in self.layers:
            if layer["type"] in self._spatial_types:
                shape = layer["output_shape"]
            elif layer["type"] == "dense":
                shape = (*shape[:-1], len(layer["neurons"]))
            elif layer["type"] == "embedding":
                shape = (*shape, layer["embedding_size"])
        return shape

    def _window(self, kind, size, strides, padding, data_format, dilation_rate=1, filters=None):
        shape = self._sample_shape()
        if len(shape) != 3:
            raise ValueError("Call fit with a 4D image batch before adding a 2D layer")
        if data_format not in ("channels_first", "channels_last"):
            raise ValueError("invalid data_format")
        if padding not in ("same", "valid"):
            raise ValueError("padding must be 'same' or 'valid'")
        first = data_format == "channels_first"
        h, w, c = (*shape[1:], shape[0]) if first else shape
        kernel = _window_pair(size, "kernel_size" if filters else "pool_size")
        strides = _window_pair(strides, "strides")
        dilation = _window_pair(dilation_rate, "dilation_rate")
        if max(strides) > 1 and max(dilation) > 1:
            raise ValueError("strides and dilation_rate cannot both exceed one")
        oh, ph = _window_axis(h, kernel[0], strides[0], dilation[0], padding)
        ow, pw = _window_axis(w, kernel[1], strides[1], dilation[1], padding)
        channels = filters or c
        return dict(type=kind, kernel_size=kernel, strides=strides, padding=padding,
                    data_format=data_format, dilation_rate=dilation, pads=(ph, pw),
                    input_shape=(h, w, c), spatial=(oh, ow), embedding_size=channels,
                    output_shape=(channels, oh, ow) if first else (oh, ow, channels))

    @_on_device
    def conv2d(self, filters, kernel_size, strides=(1, 1), padding="valid",
               data_format="channels_last", dilation_rate=(1, 1), groups=1,
               activation_function=None, derivative=None, use_bias=True, bias=0,
               initialization=None, kernel_regularizer=None, bias_regularizer=None,
               activity_regularizer=None, kernel_constraint=None, bias_constraint=None):
        if any(type(v) is not int or v <= 0 for v in (filters, groups)):
            raise ValueError("filters and groups must be positive integers")
        layer = self._window("conv2d", kernel_size, strides, padding, data_format, dilation_rate, filters)
        channels = layer["input_shape"][-1]
        if channels % groups or filters % groups:
            raise ValueError("groups must divide input channels and filters")
        if type(use_bias) is not bool or not math.isfinite(bias):
            raise ValueError("use_bias must be boolean and bias finite")
        f = self.Activations.linear if activation_function is None else activation_function
        if derivative is None:
            derivative = getattr(self.Derivations, "deriv_" + getattr(f, "__name__", ""), None)
        if not callable(f) or not callable(derivative):
            raise TypeError("provide an activation and its derivative")
        layer.update(groups=groups, f=f, df=derivative)
        for name, reg in zip(self._regularizer_names, (kernel_regularizer, bias_regularizer, activity_regularizer)):
            if reg is not None:
                if not isinstance(reg, self._Regularizer):
                    raise TypeError(f"{name} must be created by Neurality.Regularizers")
                layer[name] = reg
        for name, fn in (("kernel_constraint", kernel_constraint), ("bias_constraint", bias_constraint)):
            if fn is not None:
                if not callable(fn):
                    raise TypeError(f"{name} must be callable")
                layer[name] = fn
        if not use_bias and (bias_constraint is not None or bias_regularizer is not None):
            raise ValueError("bias regularization and constraints require use_bias=True")
        fan = math.prod(layer["kernel_size"]) * (channels // groups)
        fan_out = math.prod(layer["kernel_size"]) * filters
        if initialization is None or initialization in (self.Initializations.glorot, self.Initializations.kaiming):
            scale = math.sqrt(2 / (fan if initialization is self.Initializations.kaiming else fan + fan_out))
            weights = self._random_matrix(fan, filters, scale)
        else:
            weights = self._array([initialization(fan, fan_out) for _ in range(filters)])
            if self.Math.shape(weights) != (filters, fan) or not self.Math.finite(weights):
                raise ValueError("initializer must return one finite vector of length fan_in per filter")
            weights = self.Math.transpose(weights)
        layer["w"] = self.Math.reshape(weights, (*layer["kernel_size"], channels // groups, filters))
        if use_bias:
            layer["b"] = self._array([float(bias)] * filters)
        self.layers.append(layer)
        return self

    def max_pooling2d(self, pool_size=(2, 2), strides=None, padding="valid", data_format="channels_last"):
        self.layers.append(self._window("max_pooling2d", pool_size, pool_size if strides is None else strides,
                                        padding, data_format))
        return self

    def average_pooling2d(self, pool_size=(2, 2), strides=None, padding="valid", data_format="channels_last"):
        self.layers.append(self._window("average_pooling2d", pool_size, pool_size if strides is None else strides,
                                        padding, data_format))
        return self

    def flatten(self):
        shape = self._sample_shape()
        if not self._input_shape:
            raise ValueError("Call fit before flatten")
        size = math.prod(shape)
        self.layers.append(dict(type="flatten", embedding_size=size, output_shape=(size,)))
        return self

    @staticmethod
    def _offsets(layer):
        kh, kw = layer["kernel_size"]
        dh, dw = layer["dilation_rate"]
        for i in range(kh):
            for j in range(kw):
                yield i * dh, j * dw

    def _layout(self, x, layer, to_last):
        if layer["data_format"] == "channels_last":
            return x
        if self.Math.is_array(x):
            return x.transpose(0, 2, 3, 1) if to_last else x.transpose(0, 3, 1, 2)
        if to_last:
            return [[[list(pixel) for pixel in zip(*row)] for row in zip(*sample)] for sample in x]
        channels = len(x[0][0][0])
        return [[[[pixel[c] for pixel in row] for row in sample] for c in range(channels)] for sample in x]

    def _spatial_forward(self, layer, x):
        shape = self.Math.shape(x)
        if layer["type"] == "flatten":
            return self.Math.reshape(x, (shape[0], layer["embedding_size"])), {"shape": shape}
        x = self._layout(x, layer, True)
        if self.Math.shape(x)[1:] != layer["input_shape"]:
            raise ValueError("image shape does not match layer input")
        if self.Math.is_array(x):
            result, cache = self._array_windows(layer, x)
        else:
            result, cache = self._python_windows(layer, x)
        if layer["type"] == "conv2d":
            if "b" in layer:
                result = self.Math.add_bias(result, layer["b"])
            cache["linear"] = result
            result = layer["f"](result)
        out = self.Math.reshape(result, (shape[0], *layer["spatial"], layer["embedding_size"]))
        if "activity_regularizer" in layer:
            cache["activity"] = out
        return self._layout(out, layer, False), cache

    def _spatial_backward(self, layer, cache, gradient):
        if layer["type"] == "flatten":
            return self.Math.reshape(gradient, cache["shape"]), {}
        grad = self.Math.rows(self._layout(gradient, layer, True))
        updates = {}
        if layer["type"] == "conv2d":
            if "activity_regularizer" in layer:
                output = cache["activity"]
                extra = layer["activity_regularizer"].gradient(self.Math.rows(output))
                grad = self.Math.add(grad, self.Math.div(extra, len(output)))
            if layer["f"] is self.Activations.softmax and layer["df"] is self.Derivations.deriv_softmax:
                prob = layer["f"](cache["linear"])
                if self.Math.is_array(prob):
                    grad = prob * (grad - (grad * prob).sum(-1, keepdims=True))
                else:
                    grad = self._softmax_product(prob, grad)
            else:
                grad = self.Math.mul(grad, layer["df"](cache["linear"]))
            if "b" in layer:
                updates["b"] = grad.sum(0) if self.Math.is_array(grad) else list(map(sum, zip(*grad)))
        if self.Math.is_array(grad):
            dx = self._array_fold(layer, cache, grad, updates)
        else:
            dx = self._python_fold(layer, cache, grad, updates)
        for field, key in (("w", "kernel_regularizer"), ("b", "bias_regularizer")):
            if key in layer:
                updates[field] = self.Math.add(updates[field], layer[key].gradient(layer[field]))
        return self._layout(dx, layer, False), updates

    def _slices(self, layer):
        oh, ow = layer["spatial"]
        sy, sx = layer["strides"]
        for y, x in self._offsets(layer):
            yield slice(y, y + oh * sy, sy), slice(x, x + ow * sx, sx)

    def _array_windows(self, layer, x):
        """Stack strided views, keeping window positions in row-major order."""
        xp = self.Math.namespace(x)
        n, h, w, c = x.shape
        pads = [(0, 0), *layer["pads"], (0, 0)]
        maximum = layer["type"] == "max_pooling2d"
        padded = xp.pad(x, pads, constant_values=-math.inf if maximum else 0)
        slices = list(self._slices(layer))
        patches = xp.stack([padded[:, y, z, :] for y, z in slices], axis=-2)
        patches = patches.reshape(-1, len(slices), c)
        cache = {"shape": padded.shape}
        if maximum:
            cache["indices"] = xp.argmax(patches, axis=1)
            return xp.max(patches, axis=1), cache
        if layer["type"] == "average_pooling2d":
            valid = xp.pad(xp.ones((1, h, w, 1), dtype=x.dtype), pads)
            counts = sum(valid[:, y, z, :] for y, z in slices)
            cache["counts"] = counts
            summed = patches.sum(1).reshape(n, *layer["spatial"], c)
            return (summed / counts).reshape(-1, c), cache
        groups = layer["groups"]
        weights = layer["w"].reshape(-1, layer["embedding_size"])
        parts = [part.reshape(len(patches), -1) for part in xp.split(patches, groups, axis=2)]
        cache["parts"] = parts
        products = [a @ b for a, b in zip(parts, xp.split(weights, groups, axis=1))]
        return xp.concatenate(products, axis=1), cache

    def _array_fold(self, layer, cache, grad, updates):
        xp = self.Math.namespace(grad)
        n, _, _, c = cache["shape"]
        oh, ow = layer["spatial"]
        if "parts" in cache:
            groups = layer["groups"]
            weights = layer["w"].reshape(-1, layer["embedding_size"])
            pieces = xp.split(grad, groups, axis=1)
            dw = [a.T @ g for a, g in zip(cache["parts"], pieces)]
            updates["w"] = xp.concatenate(dw, axis=1).reshape(layer["w"].shape)
            dx = [(g @ b.T).reshape(len(grad), -1, c // groups)
                  for g, b in zip(pieces, xp.split(weights, groups, axis=1))]
            dx = xp.concatenate(dx, axis=2)
        elif "counts" in cache:
            share = grad.reshape(n, oh, ow, c) / cache["counts"]
        # Accumulate overlapping windows before removing padding.
        result = xp.zeros(cache["shape"], dtype=grad.dtype)
        for k, (y, x) in enumerate(self._slices(layer)):
            if "parts" in cache:
                contribution = dx[:, k, :].reshape(n, oh, ow, c)
            elif "indices" in cache:
                contribution = (grad * (cache["indices"] == k)).reshape(n, oh, ow, c)
            else:
                contribution = share
            result[:, y, x, :] += contribution
        top, left = (p[0] for p in layer["pads"])
        h, w, _ = layer["input_shape"]
        return result[:, top:top+h, left:left+w, :]

    def _positions(self, layer, batch):
        h, w, _ = layer["input_shape"]
        oh, ow = layer["spatial"]
        sy, sx = layer["strides"]
        top, left = (p[0] for p in layer["pads"])
        offsets = list(self._offsets(layer))
        for b in range(batch):
            for i in range(oh):
                for j in range(ow):
                    positions = []
                    for k, (dy, dx) in enumerate(offsets):
                        y, x = i * sy + dy - top, j * sx + dx - left
                        if 0 <= y < h and 0 <= x < w:
                            positions.append((k, y, x))
                    yield b, positions

    def _python_windows(self, layer, x):
        c = layer["input_shape"][-1]
        f = layer["embedding_size"]
        groups = layer.get("groups", 1)
        width = c // groups
        outputs = []
        if "w" in layer:
            weights = [row for plane in layer["w"] for row in plane]
        for b, positions in self._positions(layer, len(x)):
            if "w" in layer:
                out = [0.0] * f
                for k, y, z in positions:
                    for j in range(f):
                        start = (j // (f // groups)) * width
                        out[j] += sum(x[b][y][z][start+t] * weights[k][t][j] for t in range(width))
            else:
                channels = zip(*(x[b][y][z] for _, y, z in positions))
                if layer["type"] == "max_pooling2d":
                    out = [max(values) for values in channels]
                else:
                    out = [sum(values) / len(values) for values in channels]
            outputs.append(out)
        return outputs, {"x": x}

    def _python_fold(self, layer, cache, grad, updates):
        x = cache["x"]
        dx = self.Math.unary(x, lambda _: 0.0)
        c = layer["input_shape"][-1]
        if "w" in layer:
            updates["w"] = self.Math.unary(layer["w"], lambda _: 0.0)
            weights = [row for plane in layer["w"] for row in plane]
            dw = [row for plane in updates["w"] for row in plane]
            width = c // layer["groups"]
        for (b, positions), row in zip(self._positions(layer, len(x)), grad):
            for j, g in enumerate(row):
                if "w" in layer:
                    start = (j // (len(row) // layer["groups"])) * width
                    for k, y, z in positions:
                        for t in range(width):
                            dx[b][y][z][start+t] += g * weights[k][t][j]
                            dw[k][t][j] += g * x[b][y][z][start+t]
                elif layer["type"] == "max_pooling2d":
                    _, y, z = max(positions, key=lambda p: x[b][p[1]][p[2]][j])
                    dx[b][y][z][j] += g
                else:
                    for _, y, z in positions:
                        dx[b][y][z][j] += g / len(positions)
        return dx

    def _save_spatial(self, layer, activations, derivatives):
        saved = {"type": layer["type"]}
        if layer["type"] == "flatten":
            return saved
        saved.update({k: layer[k] for k in ("kernel_size", "strides", "padding", "data_format")})
        if layer["type"] == "conv2d":
            if "kernel_constraint" in layer or "bias_constraint" in layer:
                raise ValueError("custom convolution constraints cannot be serialized")
            for field, functions in (("f", activations), ("df", derivatives)):
                saved[field] = next((k for k, fn in functions.items() if fn is layer[field]), None)
                if saved[field] is None:
                    raise ValueError("save requires built-in convolution activations and derivatives")
            saved.update(filters=layer["embedding_size"], groups=layer["groups"],
                         dilation_rate=layer["dilation_rate"], use_bias="b" in layer)
            saved.update({k: self.Math.tolist(layer[k]) for k in self._parameter_names(layer)})
            saved.update({k: vars(layer[k]) for k in self._regularizer_names if k in layer})
        return saved

    def _load_spatial(self, saved, activations, derivatives):
        kind = saved["type"]
        if kind == "flatten":
            self.flatten()
            return
        args = [saved[k] for k in ("kernel_size", "strides", "padding", "data_format")]
        if kind != "conv2d":
            self.layers.append(self._window(kind, *args))
            return
        filters, groups = saved["filters"], saved["groups"]
        if any(type(v) is not int or v <= 0 for v in (filters, groups)) or type(saved["use_bias"]) is not bool:
            raise ValueError("invalid convolution configuration")
        layer = self._window(kind, *args, saved["dilation_rate"], filters)
        channels = layer["input_shape"][-1]
        if channels % groups or filters % groups:
            raise ValueError("invalid convolution groups")
        layer.update(groups=groups, f=activations[saved["f"]], df=derivatives[saved["df"]])
        shapes = {"w": (*layer["kernel_size"], channels // groups, filters)}
        if saved["use_bias"]:
            shapes["b"] = (filters,)
        elif "bias_regularizer" in saved or "b" in saved:
            raise ValueError("unexpected convolution bias")
        for name, shape in shapes.items():
            value = self._array(saved[name])
            if self.Math.shape(value) != shape or not self.Math.finite(value):
                raise ValueError("invalid convolution parameter shape or values")
            layer[name] = value
        layer.update({k: self._Regularizer(**saved[k]) for k in self._regularizer_names if k in saved})
        self.layers.append(layer)

    def embedding(self, vocab_size, embedding_size):
        if self.layers:
            raise ValueError("embedding must be the first layer")
        if any(type(size) is not int or size <= 0 for size in (vocab_size, embedding_size)):
            raise ValueError("vocab_size and embedding_size must be positive integers")
        self.layers.append({"type": "embedding", "vocab_size": vocab_size,
                            "embedding_size": embedding_size,
                            "weights": self._random_matrix(vocab_size, embedding_size, 1 / math.sqrt(embedding_size))})
        return self

    def positional_embedding(self, max_length):
        if type(max_length) is not int or max_length <= 0:
            raise ValueError("max_length must be a positive integer")
        size = self._feature_size()
        self.layers.append({"type": "positional_embedding", "embedding_size": size,
                            "max_length": max_length,
                            "weights": self._random_matrix(max_length, size, 1 / math.sqrt(size))})
        return self

    def norm(self, epsilon=1e-5):
        if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be positive and finite")
        size = self._feature_size()
        self.layers.append({"type": "norm", "embedding_size": size, "epsilon": float(epsilon),
                            "gamma": self._array([1.0] * size, self._backend),
                            "beta": self._array([0.0] * size, self._backend)})
        return self

    def dropout(self, rate=0.1):
        if (isinstance(rate, bool) or not isinstance(rate, (int, float))
                or not math.isfinite(rate) or not 0 <= rate < 1):
            raise ValueError("rate must be in [0, 1)")
        self.layers.append({"type": "dropout", "embedding_size": self._feature_size(),
                            "rate": float(rate)})
        return self

    def residual_start(self):
        self.layers.append({"type": "residual_start", "embedding_size": self._feature_size()})
        return self

    def residual_end(self):
        depth = 0
        for layer in reversed(self.layers):
            if layer["type"] == "residual_end":
                depth += 1
            elif layer["type"] == "residual_start":
                if depth == 0:
                    if layer["embedding_size"] != self._feature_size():
                        raise ValueError("residual input and output feature sizes must match")
                    self.layers.append({"type": "residual_end", "embedding_size": self._feature_size()})
                    return self
                depth -= 1
        raise ValueError("residual_end requires a matching residual_start")

    def _validate_residuals(self):
        depth = 0
        for layer in self.layers:
            if layer["type"] == "residual_start":
                depth += 1
            elif layer["type"] == "residual_end":
                depth -= 1
                if depth < 0:
                    raise ValueError("unmatched residual_end")
        if depth:
            raise ValueError("residual_start requires a matching residual_end")

    def attention(self, key_size=None, causal=False, embedding_size=None):
        if embedding_size is not None:
            if type(embedding_size) is not int or embedding_size <= 0:
                raise ValueError("embedding_size must be a positive integer")
            if self.layers and embedding_size != self._feature_size():
                raise ValueError("embedding_size must match the previous layer output")
            if not self.layers:
                self.INPUT_SIZE = embedding_size
        size = self._feature_size()
        key_size = size if key_size is None else key_size
        if type(key_size) is not int or key_size <= 0:
            raise ValueError("key_size must be a positive integer")
        if type(causal) is not bool:
            raise ValueError("causal must be a boolean")
        self.layers.append({"type": "attention", "embedding_size": size,
                            "key_size": key_size, "causal": causal,
                            "Wq": self._random_matrix(size, key_size, math.sqrt(2 / (size + key_size))),
                            "Wk": self._random_matrix(size, key_size, math.sqrt(2 / (size + key_size))),
                            "Wv": self._random_matrix(size, size, 1 / math.sqrt(size))})
        return self

    def multihead_attention(self, num_heads, causal=False, embedding_size=None):
        if embedding_size is not None:
            if type(embedding_size) is not int or embedding_size <= 0:
                raise ValueError("embedding_size must be a positive integer")
            if self.layers and embedding_size != self._feature_size():
                raise ValueError("embedding_size must match the previous layer output")
            if not self.layers:
                self.INPUT_SIZE = embedding_size
        size = self._feature_size()
        if type(num_heads) is not int or num_heads <= 0 or size % num_heads:
            raise ValueError("num_heads must be positive and divide the feature size")
        if type(causal) is not bool:
            raise ValueError("causal must be a boolean")
        layer = {"type": "multihead_attention", "embedding_size": size,
                 "num_heads": num_heads, "causal": causal}
        for name in ("Wq", "Wk", "Wv", "Wo"):
            layer[name] = self._random_matrix(size, size, 1 / math.sqrt(size))
        self.layers.append(layer)
        return self

    def save(self, path):
        self._validate_residuals()
        activations, derivatives = self._model_functions()
        layers = []
        for layer in self.layers:
            if layer["type"] == "dense":
                neurons = []
                for neuron in layer["neurons"]:
                    activation = next((name for name, fn in activations.items() if fn is neuron["f"]), None)
                    derivative = next((name for name, fn in derivatives.items() if fn is neuron["df"]), None)
                    if activation is None or derivative is None:
                        raise ValueError("save only supports built-in Neurality activations and derivatives")
                    neurons.append({"w": self.Math.tolist(neuron["w"]), "b": float(neuron["b"]),
                                    "activation": activation, "derivative": derivative})
                saved = {"type": "dense", "neurons": neurons}
                saved.update({k: asdict(layer[k]) for k in self._regularizer_names if k in layer})
                layers.append(saved)
            elif layer["type"] in self._spatial_types:
                layers.append(self._save_spatial(layer, activations, derivatives))
            else:
                layers.append({name: self.Math.tolist(value) if name in self._parameter_names(layer) else value
                               for name, value in layer.items()})
        payload = {"format": "neurality", "version": 2, "input_size": self.INPUT_SIZE, "layers": layers}
        if any(l["type"] in self._spatial_types for l in self.layers):
            payload["input_shape"] = list(self._input_shape)
        self._from_model_dict(payload, backend=self._backend)
        serialized = json.dumps(payload, indent=2, allow_nan=False)
        with open(path, "w", encoding="utf-8") as file:
            file.write(serialized)
        return self

    @classmethod
    def load(cls, path, backend=None, *, seed=None):
        with open(path, encoding="utf-8") as file:
            return cls._from_model_dict(json.load(file), backend=backend, seed=seed)

    @classmethod
    def _from_model_dict(cls, payload, backend=None, *, seed=None):
        try:
            if (not isinstance(payload, dict) or payload.get("format") != "neurality"
                    or type(payload.get("version")) is not int or payload["version"] not in (1, 2)):
                raise ValueError("unsupported model format or version")
            if type(payload["input_size"]) is not int or payload["input_size"] <= 0:
                raise ValueError("input_size must be a positive integer")
            if not isinstance(payload["layers"], list):
                raise ValueError("layers must be a list")
            model = cls(backend=backend, seed=seed)
            model.INPUT_SIZE = payload["input_size"]
            if "input_shape" in payload:
                shape = tuple(payload["input_shape"])
                if (len(shape) not in (1, 2, 3) or shape[-1] != model.INPUT_SIZE
                        or any(type(n) is not int or n <= 0 for n in shape)):
                    raise ValueError("invalid input_shape")
                model._input_shape = shape
            activations, derivatives = cls._model_functions()
            for i, saved in enumerate(payload["layers"]):
                if payload["version"] == 1:
                    saved = {"type": "dense", "neurons": saved}
                kind = saved["type"]
                size = model._feature_size()
                if kind == "dense":
                    if not isinstance(saved["neurons"], list) or not saved["neurons"]:
                        raise ValueError("each dense layer must contain neurons")
                    neurons = []
                    for j, neuron in enumerate(saved["neurons"]):
                        weights = model._array(neuron["w"])
                        bias = float(neuron["b"])
                        if cls.Math.shape(weights) != (size,) or not cls.Math.finite(weights) or not math.isfinite(bias):
                            raise ValueError("invalid model weights or bias")
                        neurons.append({"w": weights, "b": bias, "f": activations[neuron["activation"]],
                                        "df": derivatives[neuron["derivative"]], "id": f"P-{i}-{j}"})
                    if any(p["f"] is not neurons[0]["f"] for p in neurons):
                        raise ValueError("all neurons in a layer must use the same activation")
                    regularizers = {k: cls._Regularizer(**saved[k]) for k in cls._regularizer_names if k in saved}
                    model._append_dense(neurons, **regularizers)
                elif kind in model._spatial_types:
                    model._load_spatial(saved, activations, derivatives)
                elif kind in ("residual_start", "residual_end"):
                    if saved["embedding_size"] != size:
                        raise ValueError("invalid residual feature size")
                    getattr(model, kind)()
                elif kind in ("embedding", "attention", "multihead_attention", "positional_embedding", "norm", "dropout"):
                    dimension = saved["embedding_size"]
                    if type(dimension) is not int or dimension <= 0:
                        raise ValueError("embedding_size must be a positive integer")
                    layer = {"type": kind, "embedding_size": dimension}
                    if kind == "embedding":
                        vocab = saved["vocab_size"]
                        if model.layers or type(vocab) is not int or vocab <= 0:
                            raise ValueError("invalid embedding configuration")
                        layer["vocab_size"] = vocab
                        shapes = {"weights": (vocab, dimension)}
                    elif kind == "attention":
                        key = saved["key_size"]
                        if dimension != size or type(key) is not int or key <= 0 or type(saved["causal"]) is not bool:
                            raise ValueError("invalid attention configuration")
                        layer.update(key_size=key, causal=saved["causal"])
                        shapes = {"Wq": (dimension, key), "Wk": (dimension, key), "Wv": (dimension, dimension)}
                    elif kind == "multihead_attention":
                        heads = saved["num_heads"]
                        if dimension != size or type(heads) is not int or heads <= 0 or dimension % heads or type(saved["causal"]) is not bool:
                            raise ValueError("invalid multihead attention configuration")
                        layer.update(num_heads=heads, causal=saved["causal"])
                        shapes = {name: (dimension, dimension) for name in ("Wq", "Wk", "Wv", "Wo")}
                    elif kind == "positional_embedding":
                        length = saved["max_length"]
                        if dimension != size or type(length) is not int or length <= 0:
                            raise ValueError("invalid positional embedding configuration")
                        layer["max_length"] = length
                        shapes = {"weights": (length, dimension)}
                    elif kind == "dropout":
                        rate = saved["rate"]
                        if (dimension != size or isinstance(rate, bool)
                                or not isinstance(rate, (int, float)) or not math.isfinite(rate)
                                or not 0 <= rate < 1):
                            raise ValueError("invalid dropout configuration")
                        layer["rate"] = float(rate)
                        shapes = {}
                    else:
                        epsilon = saved["epsilon"]
                        if dimension != size or isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)) or not math.isfinite(epsilon) or epsilon <= 0:
                            raise ValueError("invalid normalization configuration")
                        layer["epsilon"] = float(epsilon)
                        shapes = {"gamma": (dimension,), "beta": (dimension,)}
                    for name, shape in shapes.items():
                        value = model._array(saved[name])
                        if cls.Math.shape(value) != shape or not cls.Math.finite(value):
                            raise ValueError("invalid layer parameter shape or values")
                        layer[name] = value
                    model.layers.append(layer)
                else:
                    raise ValueError("unsupported layer type")
            model._validate_residuals()
            return model
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid Neurality model file: {error}") from error

    @_on_device
    def dense(self, number, activation_function, derivative=None, bias=0,
              initialization=None, kernel_regularizer=None, bias_regularizer=None, activity_regularizer=None):
        regularizers = {}
        for name, reg in zip(self._regularizer_names, (kernel_regularizer, bias_regularizer, activity_regularizer)):
            if reg is not None:
                if not isinstance(reg, self._Regularizer):
                    raise TypeError(f"{name} must be created by Neurality.Regularizers or be None")
                regularizers[name] = reg
        if initialization is not None and not callable(initialization):
            raise TypeError("initialization must be callable or None")
        if type(number) is not int or number <= 0:
            raise ValueError("number must be a positive integer")
        if not math.isfinite(bias):
            raise ValueError("bias must be finite")
        input_size = self._feature_size()
        layer_id = len(self.perceptrons)
        if derivative is None:
            derivative = getattr(
                self.Derivations,
                f"deriv_{activation_function.__name__}"
            )

        if self._backend.is_mlx and initialization in (
                None, self.Initializations.kaiming, self.Initializations.glorot):
            scale = 0.1
            if initialization is not None:
                fan = input_size if initialization is self.Initializations.kaiming else input_size + number
                scale = math.sqrt(2 / fan)
            weights = self._random_matrix(input_size, number, scale)
            biases = self._array([bias] * number)
            neurons = [{"id": f"P-{layer_id}-{j}", "f": activation_function, "df": derivative}
                       for j in range(number)]
            return self._append_dense(neurons, weights, biases, **regularizers)

        layer = []
        for x in range(number):
            if initialization is None:
                weights = self._random_matrix(1, input_size, 0.1)[0]
            elif initialization in (self.Initializations.kaiming, self.Initializations.glorot):
                scale = math.sqrt(2 / (input_size if initialization is self.Initializations.kaiming else input_size + number))
                weights = self._random_matrix(1, input_size, scale)[0]
            else:
                weights = initialization(input_size, number)
            weights = self._array(weights, self._backend)
            if self.Math.shape(weights) != (input_size,) or not self.Math.finite(weights):
                raise ValueError("initialization must return finite weights with shape (fan_in,)")
            layer.append({
                "w": weights,
                "b": float(bias),
                "f": activation_function,
                "df": derivative,
                "id": f"P-{layer_id}-{x}"
            })
        return self._append_dense(layer, **regularizers)

    @_on_device
    def regularization_loss(self):
        """Sum dense and convolution penalties after forward and before updating parameters."""
        total = 0.0
        for i, layer in enumerate(self.layers):
            if "activity_regularizer" in layer:
                if not hasattr(self, "_caches") or i >= len(self._caches) or "activity" not in self._caches[i]:
                    raise ValueError("Call forward before computing activity regularization")
                activity = self._caches[i]["activity"]
                total = total + layer["activity_regularizer"](activity) / len(activity)
            if "bias_regularizer" in layer:
                biases = layer["b"] if "b" in layer else [p["b"] for p in layer["neurons"]]
                total = total + layer["bias_regularizer"](biases)
            regularizer = layer.get("kernel_regularizer")
            if regularizer is not None:
                weights = layer["w"] if "w" in layer else self.Math.stack_columns(
                    [p["w"] for p in layer["neurons"]])
                total = total + regularizer(weights)
        return float(total)

    def _activity_delta(self, layer, cache, slope):
        # Fused losses already supply dL/dz. Transform only the activity penalty from dL/da.
        activity = cache["activity"]
        rows = self.Math.rows(activity)
        grad = self.Math.div(layer["activity_regularizer"].gradient(rows), len(activity))
        if slope is None:
            # Only softmax and fused sigmoid/BCE skip the elementwise slope.
            neuron = layer["neurons"][0] if "neurons" in layer else layer
            if neuron["f"] is self.Activations.softmax:
                if self.Math.is_array(rows):
                    return rows * (grad - (rows * grad).sum(-1, keepdims=True))
                return self._softmax_product(rows, grad)
            slope = self.Math.mul(rows, self.Math.sub(1, rows))
        return self.Math.mul(grad, slope)

    def _append_dense(self, neurons, weights=None, biases=None, **regularizers):
        layer = {"type": "dense", "neurons": neurons, **regularizers}
        if self._backend.is_mlx:
            with self.Math.mlx().stream(self.device):
                self.MlxEngine.pack(layer, weights, biases)
        self.perceptrons.append(layer["neurons"])
        self.layers.append(layer)
        return self

    def _restore_rows(self, rows, shape):
        return self.Math.reshape(rows, tuple(shape[:-1]) + (self.Math.shape(rows)[-1],))

    def _prepare_input(self, data, padding_mask, training):
        self._validate_residuals()
        if training is None:
            training = self.training
        elif type(training) is not bool:
            raise ValueError("training must be a boolean")
        output = self._array(data, self._backend)
        if len(self.Math.shape(output)) == 1:
            output = output[None, :] if self._backend.is_mlx else self._array([self.Math.tolist(output)])
        shape = self.Math.shape(output)
        embedding_input = bool(self.layers and self.layers[0]["type"] == "embedding")
        if any(l["type"] in self._spatial_types for l in self.layers) and shape[1:] != self._input_shape:
            raise ValueError("data must match the original sample shape")
        if len(shape) == 4 and padding_mask is not None:
            raise ValueError("sequence padding masks are not supported for images")
        if (len(shape) not in (2, 3, 4) or not all(shape) or not self.Math.finite(output)
                or (embedding_input and len(shape) != 2)
                or (not embedding_input and shape[-1] != self.INPUT_SIZE)):
            raise ValueError("data must be finite and match the model input shape")
        masks = None
        if padding_mask is not None:
            mask = self._array(padding_mask) if self._backend.is_mlx else self.Math.tolist(padding_mask)
            mask_shape = self.Math.shape(mask)
            batch = shape[0] if embedding_input or len(shape) == 3 else 1
            length = shape[1] if embedding_input else shape[-2]
            if batch == 1 and mask_shape == (length,):
                mask = mask[None, :] if self._backend.is_mlx else [mask]
                mask_shape = (1, length)
            binary = (bool(((mask == 0) | (mask == 1)).all()) if self._backend.is_mlx
                      else all(v in (0, 1) for v in self.Math.flatten(mask)))
            if mask_shape != (batch, length) or not binary:
                raise ValueError("padding_mask must contain 0 or 1 with shape (batch, sequence)")
            masks = mask
        if self._backend.is_mlx and embedding_input:
            mx = self.Math.mlx()
            valid = (output == mx.floor(output)) & (output >= 0) & (output < self.layers[0]["vocab_size"])
            if not bool(mx.all(valid)):
                raise ValueError("token IDs must be integers in [0, vocab_size)")
        return output, masks, training

    def _log_forward(self, training):
        mode = "Training" if training else "Inference"
        print(f"Neurality | Forward Pass | {self._backend.name} | {mode}")
        names = {"conv2d": "Conv2D", "max_pooling2d": "MaxPooling2D",
                 "average_pooling2d": "AveragePooling2D", "norm": "LayerNorm",
                 "multihead_attention": "MultiHeadAttention"}
        # Each cached input is also the preceding layer's output.
        for index, layer in enumerate(self.layers, 1):
            kind = layer["type"]
            value = self.layer_inputs[index] if index < len(self.layers) else self.output
            shape = self.Math.shape(value)
            print(f"\n[{index:02d}] {names.get(kind, kind.replace('_', ' ').title())}")
            fields = [("Input", self.Math.shape(self.layer_inputs[index - 1]))]
            if "kernel_size" in layer:
                if kind == "conv2d":
                    fields.append(("Kernel", self.Math.shape(layer["w"])))
                else:
                    fields.append(("Pool size", layer["kernel_size"]))
                fields.extend([("Stride", layer["strides"]), ("Padding", layer["padding"])])
            if kind == "dropout":
                fields.append(("Rate", layer["rate"]))
            activation = layer["neurons"][0]["f"] if kind == "dense" else layer.get("f")
            if activation is not None:
                name = getattr(activation, "__name__", type(activation).__name__)
                fields.append(("Activation", "ReLU" if name == "relu" else name.capitalize()))
            fields.append(("Output", shape))
            for label, item in fields:
                print(f" ├── {label:<12}{item}")

            if self.Math.is_array(value):
                xp = self.Math.namespace(value)
                flat = value.reshape(-1)
                stats = [float(fn(flat)) for fn in (xp.min, xp.max, xp.mean, xp.std)]
                preview = flat[:5].tolist()
            else:
                flat = self.Math.flatten(value)
                mean = sum(flat) / len(flat)
                std = math.sqrt(sum((x - mean) ** 2 for x in flat) / len(flat))
                stats = [min(flat), max(flat), mean, std]
                preview = flat[:5]
            print(" ├── Statistics")
            for label, number in zip(("Min", "Max", "Mean", "Std"), stats):
                branch = "└" if label == "Std" else "├"
                print(f" │   {branch}── {label:<8}{number:.6f}")
            snippet = ", ".join(f"{x:.4f}" for x in preview)
            suffix = ", ..." if math.prod(shape) > 5 else ""
            print(f" └── Preview     [{snippet}{suffix}]")

    @_on_device
    def forward(self, data, padding_mask=None, training=None, *, verbose=False):
        """Run a forward pass and optionally print per-layer output statistics."""
        if type(verbose) is not bool:
            raise ValueError("verbose must be a boolean")
        output, masks, training = self._prepare_input(data, padding_mask, training)
        result = self._forward(output, masks, training)
        if verbose:
            self._log_forward(training)
        return result

    def _forward(self, output, masks, training):
        engine = self._mlx_engine
        self._engine_pass = engine is not None and engine.prepare()
        if self._engine_pass:
            result = engine.forward(engine.params(), output, masks, self._ensure_key(), training)
            self.output, self.layer_inputs, self._caches, self._mlx_key = result
            self.Math.mlx().eval(self.output, self._mlx_key)
            self.layer_linear = [cache.get("linear") for cache in self._caches]
            return self.output
        self.layer_inputs, self.layer_linear, self._caches = [], [], []
        residuals = []
        for layer in self.layers:
            self.layer_inputs.append(output)
            shape = self.Math.shape(output)
            kind = layer["type"]
            if kind in self._spatial_types:
                output, cache = self._spatial_forward(layer, output)
                linear = cache.get("linear")
            elif self._backend.is_mlx and kind in (
                    "embedding", "positional_embedding", "norm", "attention", "multihead_attention"):
                output, cache = self._mlx_forward_layer(layer, output, masks)
                linear = None
            elif kind == "embedding":
                ids = self.Math.tolist(output)
                if any(v != int(v) or not 0 <= v < layer["vocab_size"] for v in self.Math.flatten(ids)):
                    raise ValueError("token IDs must be integers in [0, vocab_size)")
                ids = [[int(v) for v in row] for row in ids]
                table = layer["weights"]
                output = self._array([[self.Math.tolist(table[token]) for token in row] for row in ids], self._backend)
                cache = {"ids": ids}
                linear = None
            elif kind == "dropout":
                rate = layer["rate"]
                if not training or rate == 0:
                    cache, linear = {"shape": shape, "mask": None}, None
                else:
                    keep = 1.0 - rate
                    random_values = (self._mlx_random(shape) if self._backend.is_mlx
                                     else self.Math.rand(shape, self._backend))
                    if (self._backend is self.Backends.NUMPY or self._backend.is_mlx):
                        mask = (random_values < keep).astype(random_values.dtype) / keep
                    else:
                        mask = self.Math.unary(
                            random_values,
                            lambda value: 1.0 / keep if value < keep else 0.0,
                        )
                    output = self.Math.mul(output, mask)
                    cache, linear = {"shape": shape, "mask": mask}, None
            elif kind == "positional_embedding":
                length = shape[-2]
                if length > layer["max_length"]:
                    raise ValueError("sequence exceeds positional embedding max_length")
                sequences = [output] if len(shape) == 2 else output
                result = [[self.Math.add(row, layer["weights"][pos]) for pos, row in enumerate(sequence)] for sequence in sequences]
                output = self._array(result[0] if len(shape) == 2 else result, self._backend)
                cache, linear = {"shape": shape}, None
            elif kind == "norm":
                rows = self.Math.tolist(self.Math.rows(output))
                normalized, inverses = [], []
                for row in rows:
                    mean = sum(row) / len(row)
                    inverse = 1 / math.sqrt(sum((v - mean) ** 2 for v in row) / len(row) + layer["epsilon"])
                    normalized.append([(v - mean) * inverse for v in row])
                    inverses.append(inverse)
                result = [self.Math.add(self.Math.mul(row, layer["gamma"]), layer["beta"]) for row in normalized]
                output = self._restore_rows(self._array(result, self._backend), shape)
                cache, linear = {"shape": shape, "normalized": normalized, "inverses": inverses}, None
            elif kind == "residual_start":
                residuals.append(output)
                cache, linear = {}, None
            elif kind == "residual_end":
                skip = residuals.pop()
                if self.Math.shape(skip) != shape:
                    raise ValueError("residual input and output shapes must match")
                output = self.Math.add(output, skip)
                cache, linear = {}, None
            elif kind == "attention":
                sequences = [output] if len(shape) == 2 else [output[k] for k in range(shape[0])]
                results, caches = [], []
                for sequence_index, x in enumerate(sequences):
                    q = self.Math.matmul(x, layer["Wq"])
                    k = self.Math.matmul(x, layer["Wk"])
                    v = self.Math.matmul(x, layer["Wv"])
                    scores = self.Math.div(self.Math.matmul(q, self.Math.transpose(k)), math.sqrt(layer["key_size"]))
                    probabilities = self._attention_probabilities(scores, layer["causal"], None if masks is None else masks[sequence_index])
                    results.append(self.Math.matmul(probabilities, v))
                    caches.append((x, q, k, v, probabilities))
                output = results[0] if len(shape) == 2 else self._array(results, self._backend)
                cache, linear = {"sequences": caches, "shape": shape}, None
            elif kind == "multihead_attention":
                sequences = [output] if len(shape) == 2 else [output[k] for k in range(shape[0])]
                width = layer["embedding_size"] // layer["num_heads"]
                results, caches = [], []
                for sequence_index, x in enumerate(sequences):
                    projections = [self.Math.tolist(self.Math.matmul(x, layer[name])) for name in ("Wq", "Wk", "Wv")]
                    head_outputs, head_caches = [], []
                    for head in range(layer["num_heads"]):
                        start = head * width
                        q, k, v = [self._array([row[start:start + width] for row in projection], self._backend) for projection in projections]
                        scores = self.Math.div(self.Math.matmul(q, self.Math.transpose(k)), math.sqrt(width))
                        probabilities = self._attention_probabilities(scores, layer["causal"], None if masks is None else masks[sequence_index])
                        head_outputs.append(self.Math.tolist(self.Math.matmul(probabilities, v)))
                        head_caches.append((q, k, v, probabilities))
                    combined = self._array([[value for head in head_outputs for value in head[row]] for row in range(shape[-2])], self._backend)
                    results.append(self.Math.matmul(combined, layer["Wo"]))
                    caches.append((x, combined, head_caches))
                output = results[0] if len(shape) == 2 else self._array(results, self._backend)
                cache, linear = {"sequences": caches, "shape": shape}, None
            else:
                x = self.Math.rows(output)
                neurons = layer["neurons"]
                weights = self.Math.stack_columns([p["w"] for p in neurons])
                linear = self.Math.add_bias(self.Math.matmul(x, weights), [p["b"] for p in neurons])
                result = self._array(neurons[0]["f"](linear), self._backend)
                output = self._restore_rows(result, shape)
                cache = {"x": x, "shape": shape, "linear": linear}
                if "activity_regularizer" in layer:
                    cache["activity"] = output
            self.layer_linear.append(linear)
            self._caches.append(cache)
        self.output = output
        return output

    @_on_device
    def step(self, data, target, gradient_function, learning_rate=None, *, padding_mask=None):
        """Train once and return pre-update predictions. Use a fresh forward before backward."""
        engine = self._mlx_engine
        if (engine is not None and engine.prepare() and gradient_function in
                (self.Gradients.gradient_mse, self.Gradients.gradient_bce, self.Gradients.gradient_cce)):
            x, masks, _ = self._prepare_input(data, padding_mask, True)
            target = self._array(target)
            embedding = self.layers and self.layers[0]["type"] == "embedding"
            prefix = x.shape if embedding else x.shape[:-1]
            shape = (*prefix, self._feature_size())
            if target.size != math.prod(shape):
                raise ValueError("target must match the output shape")
            output, self._mlx_key, updates = engine.step(
                engine.params(), x, masks, self._ensure_key(), target.reshape(shape),
                gradient_function, *engine.optimizer_args(learning_rate))
            engine.apply(updates, output)
        else:
            output = self.forward(data, padding_mask=padding_mask, training=True)
            self.backward(target, gradient_function, learning_rate)
        for name in ("layer_inputs", "layer_linear", "_caches"):
            self.__dict__.pop(name, None)
        self.output = output
        return output

    @_on_device
    def backward(self, target, gradient_function, learning_rate=None):
        if not hasattr(self, "output") or not hasattr(self, "_caches"):
            raise ValueError("Call forward before backward")
        shape = self.Math.shape(self.output)
        if self._backend.is_mlx:
            target = self._array(target)
        size = target.size if self._backend.is_mlx else len(self.Math.flatten(target))
        if len(shape) < 2 or size != math.prod(shape):
            raise ValueError("target must match the output shape")
        if self._engine_pass:
            engine = self._mlx_engine
            target = target.reshape(shape)
            if hasattr(self, "data") and self.layer_inputs and self.data.shape == self.layer_inputs[0].shape:
                if bool(self.Math.mlx().array_equal(self.data, self.layer_inputs[0])):
                    self.target = target
            if gradient_function not in (self.Gradients.gradient_mse, self.Gradients.gradient_bce,
                                         self.Gradients.gradient_cce):
                rows = self.output.reshape(-1, shape[-1])
                target = self._array(gradient_function(rows, target.reshape(rows.shape)))
                if target.shape != rows.shape:
                    raise ValueError("gradient_function must return the output shape")
                gradient_function = None
            if not engine.prepare():
                raise ValueError("Call forward again after changing the optimizer or layer functions")
            updates = engine.backward(engine.params(), self.layer_inputs, self._caches, self.output,
                                      target, gradient_function, *engine.optimizer_args(learning_rate))
            engine.apply(updates)
            return self
        target = self.Math.reshape(self._array(target, self._backend), shape)
        prediction_rows, target_rows = self.Math.rows(self.output), self.Math.rows(target)
        sigmoid_bce = (
            gradient_function is self.Gradients.gradient_bce
            and bool(self.layers) and self.layers[-1]["type"] == "dense"
            and all(p["f"] is self.Activations.sigmoid and p["df"] is self.Derivations.deriv_sigmoid
                    for p in self.layers[-1]["neurons"])
        )
        if sigmoid_bce:
            # Differentiate mean BCE directly with respect to logits, even at saturation.
            gradient = self.Math.div(self.Math.sub(prediction_rows, target_rows), math.prod(shape))
        else:
            gradient = self._array(gradient_function(prediction_rows, target_rows), self._backend)
        if self.Math.shape(gradient) != self.Math.shape(prediction_rows):
            raise ValueError("gradient_function must return the output shape")
        gradient = self.Math.reshape(gradient, shape)
        if (hasattr(self, "data") and self.layer_inputs
                and self.Math.tolist(self.layer_inputs[0]) == self.Math.tolist(self.data)):
            self.target = self._array(target, self._backend)
        parameters = []
        residual_gradients = []
        for i in reversed(range(len(self.layers))):
            layer, cache = self.layers[i], self._caches[i]
            if layer["type"] in self._spatial_types:
                gradient, updates = self._spatial_backward(layer, cache, gradient)
                parameters.extend(((i, name), layer, name, value) for name, value in updates.items())
            elif self._backend.is_mlx and layer["type"] in (
                    "embedding", "positional_embedding", "norm", "attention", "multihead_attention"):
                gradient, updates = self._mlx_backward_layer(layer, cache, gradient)
                parameters.extend(((i, name), layer, name, value) for name, value in updates.items())
            elif layer["type"] == "dense":
                neurons = layer["neurons"]
                gradient = self.Math.rows(gradient)
                weights = self.Math.stack_columns([p["w"] for p in neurons])
                derivative = None
                if sigmoid_bce and i == len(self.layers) - 1:
                    delta = gradient
                elif (neurons[0]["f"] is self.Activations.softmax
                      and neurons[0]["df"] is self.Derivations.deriv_softmax):
                    probabilities = self.Activations.softmax(cache["linear"])
                    if self._backend.is_mlx:
                        mx = self.Math.mlx()
                        if i == len(self.layers) - 1 and gradient_function is self.Gradients.gradient_cce:
                            delta = (probabilities * mx.sum(target_rows, axis=-1, keepdims=True) - target_rows) / len(target_rows)
                        else:
                            delta = probabilities * (gradient - mx.sum(probabilities * gradient, axis=-1, keepdims=True))
                    elif i == len(self.layers) - 1 and gradient_function is self.Gradients.gradient_cce:
                        targets = self.Math.tolist(target_rows)
                        delta = [[(p * sum(t) - v) / len(targets) for p, v in zip(row, t)]
                                 for row, t in zip(self.Math.tolist(probabilities), targets)]
                    else:
                        delta = self._softmax_product(self.Math.tolist(probabilities), self.Math.tolist(gradient))
                    delta = self._array(delta, self._backend)
                else:
                    derivative = self.Math.stack_columns([p["df"](self.Math.column(cache["linear"], j)) for j, p in enumerate(neurons)])
                    delta = self.Math.mul(gradient, derivative)
                if "activity_regularizer" in layer:
                    extra = self._activity_delta(layer, cache, derivative)
                    delta = self.Math.add(delta, extra)
                dw = self.Math.matmul(self.Math.transpose(cache["x"]), delta)
                if "kernel_regularizer" in layer:
                    dw = self.Math.add(dw, layer["kernel_regularizer"].gradient(weights))
                gradient = self._restore_rows(self.Math.matmul(delta, self.Math.transpose(weights)), cache["shape"])
                for j, neuron in enumerate(neurons):
                    parameters.append(((i, j, "w"), neuron, "w", self.Math.column(dw, j)))
                    db = (self.Math.mlx().sum(delta[:, j]) if self._backend.is_mlx
                          else sum(self.Math.column(delta, j)))
                    if "bias_regularizer" in layer:
                        db += layer["bias_regularizer"].gradient(neuron["b"])
                    parameters.append(((i, j, "b"), neuron, "b", db))
            elif layer["type"] == "residual_end":
                residual_gradients.append(gradient)
            elif layer["type"] == "residual_start":
                gradient = self.Math.add(gradient, residual_gradients.pop())
            elif layer["type"] == "dropout":
                mask = cache.get("mask")
                if mask is not None:
                    gradient = self.Math.mul(gradient, mask)
            elif layer["type"] == "positional_embedding":
                shape = cache["shape"]
                sequences = [self.Math.tolist(gradient)] if len(shape) == 2 else self.Math.tolist(gradient)
                dw = [[0.0] * layer["embedding_size"] for _ in range(layer["max_length"])]
                for sequence in sequences:
                    for pos, row in enumerate(sequence):
                        dw[pos] = self.Math.add(dw[pos], row)
                parameters.append(((i, "weights"), layer, "weights", self._array(dw, self._backend)))
            elif layer["type"] == "norm":
                rows = self.Math.tolist(self.Math.rows(gradient))
                gamma = self.Math.tolist(layer["gamma"])
                width = layer["embedding_size"]
                dgamma, dbeta = [0.0] * width, [0.0] * width
                inputs = []
                for dy, xhat, inverse in zip(rows, cache["normalized"], cache["inverses"]):
                    scaled = [d * g for d, g in zip(dy, gamma)]
                    avg = sum(scaled) / width
                    avg_x = sum(d * x for d, x in zip(scaled, xhat)) / width
                    inputs.append([inverse * (d - avg - x * avg_x) for d, x in zip(scaled, xhat)])
                    dgamma = [a + d * x for a, d, x in zip(dgamma, dy, xhat)]
                    dbeta = [a + d for a, d in zip(dbeta, dy)]
                gradient = self._restore_rows(self._array(inputs, self._backend), cache["shape"])
                for name, value in (("gamma", dgamma), ("beta", dbeta)):
                    parameters.append(((i, name), layer, name, self._array(value, self._backend)))
            elif layer["type"] == "multihead_attention":
                sequence_gradients = [gradient] if len(cache["shape"]) == 2 else [gradient[k] for k in range(cache["shape"][0])]
                accumulated = {name: self.Math.mul(layer[name], 0) for name in self._parameter_names(layer)}
                width = layer["embedding_size"] // layer["num_heads"]
                inputs = []
                for (x, combined, heads), dy in zip(cache["sequences"], sequence_gradients):
                    accumulated["Wo"] = self.Math.add(accumulated["Wo"], self.Math.matmul(self.Math.transpose(combined), dy))
                    dcombined = self.Math.tolist(self.Math.matmul(dy, self.Math.transpose(layer["Wo"])))
                    head_derivatives = []
                    for head, (q, k, v, probabilities) in enumerate(heads):
                        dh = self._array([row[head * width:(head + 1) * width] for row in dcombined], self._backend)
                        dv = self.Math.matmul(self.Math.transpose(probabilities), dh)
                        dp = self.Math.matmul(dh, self.Math.transpose(v))
                        ds = self.Math.div(self._array(self._softmax_product(self.Math.tolist(probabilities), self.Math.tolist(dp)), self._backend), math.sqrt(width))
                        head_derivatives.append([self.Math.tolist(value) for value in (self.Math.matmul(ds, k), self.Math.matmul(self.Math.transpose(ds), q), dv)])
                    dx = self.Math.mul(x, 0)
                    for index, name in enumerate(("Wq", "Wk", "Wv")):
                        projected = self._array([[value for head in head_derivatives for value in head[index][row]] for row in range(len(dcombined))], self._backend)
                        accumulated[name] = self.Math.add(accumulated[name], self.Math.matmul(self.Math.transpose(x), projected))
                        dx = self.Math.add(dx, self.Math.matmul(projected, self.Math.transpose(layer[name])))
                    inputs.append(dx)
                for name, value in accumulated.items():
                    parameters.append(((i, name), layer, name, value))
                gradient = inputs[0] if len(cache["shape"]) == 2 else self._array(inputs, self._backend)
            elif layer["type"] == "attention":
                sequence_gradients = [gradient] if len(cache["shape"]) == 2 else [gradient[k] for k in range(cache["shape"][0])]
                accumulated = {name: self.Math.mul(layer[name], 0) for name in self._parameter_names(layer)}
                inputs = []
                for (x, q, k, v, probabilities), dy in zip(cache["sequences"], sequence_gradients):
                    dv = self.Math.matmul(self.Math.transpose(probabilities), dy)
                    dp = self.Math.matmul(dy, self.Math.transpose(v))
                    ds = self._array(self._softmax_product(self.Math.tolist(probabilities), self.Math.tolist(dp)), self._backend)
                    ds = self.Math.div(ds, math.sqrt(layer["key_size"]))
                    dq = self.Math.matmul(ds, k)
                    dk = self.Math.matmul(self.Math.transpose(ds), q)
                    xt = self.Math.transpose(x)
                    for name, value in (("Wq", dq), ("Wk", dk), ("Wv", dv)):
                        accumulated[name] = self.Math.add(accumulated[name], self.Math.matmul(xt, value))
                    dx = self.Math.add(self.Math.matmul(dq, self.Math.transpose(layer["Wq"])), self.Math.matmul(dk, self.Math.transpose(layer["Wk"])))
                    inputs.append(self.Math.add(dx, self.Math.matmul(dv, self.Math.transpose(layer["Wv"]))))
                for name, value in accumulated.items():
                    parameters.append(((i, name), layer, name, value))
                gradient = inputs[0] if len(cache["shape"]) == 2 else self._array(inputs, self._backend)
            else:
                dw = [[0.0] * layer["embedding_size"] for _ in range(layer["vocab_size"])]
                for tokens, sequence in zip(cache["ids"], self.Math.tolist(gradient)):
                    for token, values in zip(tokens, sequence):
                        dw[token] = self.Math.add(dw[token], values)
                parameters.append(((i, "weights"), layer, "weights", self._array(dw, self._backend)))
        self._optimizer.step(parameters, learning_rate=learning_rate)
        for layer in self.layers:
            if layer["type"] == "conv2d":
                for field, key in (("w", "kernel_constraint"), ("b", "bias_constraint")):
                    if key in layer:
                        value = self._array(layer[key](layer[field]))
                        if self.Math.shape(value) != self.Math.shape(layer[field]) or not self.Math.finite(value):
                            raise ValueError(f"{key} must preserve shape and return finite values")
                        layer[field] = value
        if self._backend.is_mlx:
            self.Math.mlx().eval([obj[name] for _, obj, name, _ in parameters], self._optimizer.state)
        return self

    def _mlx_forward_layer(self, layer, x, masks):
        """Batched MLX kernels; caches stay on the selected device."""
        mx = self.Math.mlx()
        kind, shape = layer["type"], x.shape
        cache = {}
        if kind == "embedding":
            ids = x.astype(mx.int32)
            cache["ids"] = ids
            return layer["weights"][ids], cache
        if kind == "positional_embedding":
            length = shape[-2]
            if length > layer["max_length"]:
                raise ValueError("sequence exceeds positional embedding max_length")
            return x + layer["weights"][:length], cache
        if kind == "norm":
            centered = x - mx.mean(x, axis=-1, keepdims=True)
            inverse = 1 / mx.sqrt(mx.mean(centered ** 2, axis=-1, keepdims=True) + layer["epsilon"])
            normalized = centered * inverse
            cache.update(normalized=normalized, inverse=inverse)
            return normalized * layer["gamma"] + layer["beta"], cache

        batch = x[None, ...] if len(shape) == 2 else x
        heads = layer.get("num_heads", 1)
        def split(value):
            return value.reshape(batch.shape[0], batch.shape[1], heads, -1).transpose(0, 2, 1, 3)
        q, k, v = (split(batch @ layer[name]) for name in ("Wq", "Wk", "Wv"))
        scores = (q @ k.swapaxes(-1, -2)) / math.sqrt(q.shape[-1])
        length = batch.shape[1]
        allowed = mx.ones((batch.shape[0], 1, length, length), dtype=mx.bool_)
        if layer["causal"]:
            allowed = allowed & mx.tril(mx.ones((length, length), dtype=mx.bool_))
        if masks is not None:
            allowed = allowed & masks.astype(mx.bool_)[:, None, None, :]
        masked = mx.where(allowed, scores, -mx.inf)
        high = mx.max(masked, axis=-1, keepdims=True)
        high = mx.where(mx.isfinite(high), high, 0)
        values = mx.exp(mx.where(allowed, scores - high, -mx.inf))
        total = mx.sum(values, axis=-1, keepdims=True)
        probabilities = values / mx.where(total > 0, total, 1)
        attended = probabilities @ v
        combined = attended.transpose(0, 2, 1, 3).reshape(batch.shape)
        result = combined @ layer["Wo"] if kind == "multihead_attention" else combined
        cache.update(x=batch, q=q, k=k, v=v, probabilities=probabilities, combined=combined)
        return (result[0] if len(shape) == 2 else result), cache

    def _mlx_backward_layer(self, layer, cache, gradient):
        """Manual tensor gradients, including repeated embedding IDs and masked rows."""
        mx = self.Math.mlx()
        kind = layer["type"]
        if kind == "embedding":
            dw = mx.zeros_like(layer["weights"]).at[cache["ids"].reshape(-1)].add(
                gradient.reshape(-1, layer["embedding_size"]))
            return gradient, {"weights": dw}
        if kind == "positional_embedding":
            rows = mx.sum(gradient, axis=0) if gradient.ndim == 3 else gradient
            dw = mx.zeros_like(layer["weights"])
            dw[:rows.shape[0]] = rows
            return gradient, {"weights": dw}
        if kind == "norm":
            normalized = cache["normalized"]
            scaled = gradient * layer["gamma"]
            dx = cache["inverse"] * (scaled - mx.mean(scaled, axis=-1, keepdims=True)
                 - normalized * mx.mean(scaled * normalized, axis=-1, keepdims=True))
            axes = tuple(range(gradient.ndim - 1))
            return dx, {"gamma": mx.sum(gradient * normalized, axis=axes),
                        "beta": mx.sum(gradient, axis=axes)}

        x, q, k, v = (cache[name] for name in ("x", "q", "k", "v"))
        probabilities = cache["probabilities"]
        dy = gradient[None, ...] if gradient.ndim == 2 else gradient
        updates = {}
        def weight_gradient(inputs, outputs):
            return inputs.reshape(-1, inputs.shape[-1]).T @ outputs.reshape(-1, outputs.shape[-1])
        if kind == "multihead_attention":
            updates["Wo"] = weight_gradient(cache["combined"], dy)
            dy = dy @ layer["Wo"].T
        dh = dy.reshape(x.shape[0], x.shape[1], v.shape[1], v.shape[-1]).transpose(0, 2, 1, 3)
        dv = probabilities.swapaxes(-1, -2) @ dh
        dp = dh @ v.swapaxes(-1, -2)
        ds = probabilities * (dp - mx.sum(probabilities * dp, axis=-1, keepdims=True)) / math.sqrt(q.shape[-1])
        derivatives = (ds @ k, ds.swapaxes(-1, -2) @ q, dv)
        dx = mx.zeros_like(x)
        for name, derivative in zip(("Wq", "Wk", "Wv"), derivatives):
            projected = derivative.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], -1)
            updates[name] = weight_gradient(x, projected)
            dx = dx + projected @ layer[name].T
        return (dx[0] if gradient.ndim == 2 else dx), updates

    @staticmethod
    def _attention_probabilities(scores, causal, mask):
        rows = Neurality.Math.tolist(scores)
        result = []
        for row_index, row in enumerate(rows):
            allowed = [j for j in range(len(row)) if (mask is None or mask[j]) and (not causal or j <= row_index)]
            if not allowed:
                result.append([0.0] * len(row))
                continue
            high = max(row[j] for j in allowed)
            allowed = set(allowed)
            values = [math.exp(row[j] - high) if j in allowed else 0.0 for j in range(len(row))]
            total = sum(values)
            result.append([value / total for value in values])
        backend = Neurality.Backends.NUMPY if Neurality.Math.is_numpy(scores) else Neurality.Backends.PYTHON
        return Neurality.Math.array(result, backend)

    @staticmethod
    def _softmax_product(probabilities, gradients):
        result = []
        for row, gradient in zip(probabilities, gradients):
            dot = sum(p * g for p, g in zip(row, gradient))
            result.append([p * (g - dot) for p, g in zip(row, gradient)])
        return result
