# MLX on CPU and GPU

[Documentation index](README.md) · [Backends](backends.md) · [API](api.md)

## Install on Apple Silicon

From the project root, create a virtual environment and register its notebook kernel.

```sh
python3.14 -m venv .venv-mlx
.venv-mlx/bin/python -m pip install mlx==0.32.5 numpy ipykernel
.venv-mlx/bin/python -m ipykernel install --user --name neurality-mlx --display-name "Neurality MLX (Python 3.14)"
```

Select **Neurality MLX (Python 3.14)** in the [Transformer notebook](../examples/simple_transformer/simple_transformer.ipynb).
The first cell prints the interpreter path and GPU availability. Use `N.Backends.MLX_CPU` to
run on CPU. Selecting an unavailable GPU raises an error. Python and NumPy work without MLX.

## Training

```python
from lib.neurality import Neurality as N

model = N("mlx_gpu", seed=42).dense(1, N.Activations.sigmoid)
model.optimizer(N.Optimizers.Adam())
x, y = [[0, 1], [1, 0]], [[1], [0]]
prediction = model.step(x, y, N.Gradients.gradient_bce)
print(model.device, N.Loss.loss_bce(prediction, y))
```

The enum choices are `MLX_CPU` and `MLX_GPU`. Their string values are `mlx_cpu` and
`mlx_gpu`. MLX uses shared memory on Apple Silicon. Check `model.device` to see which
stream the model uses. Each call restores the previous stream on return.

`MlxEngine` uses float32 arrays, dense weight matrices, explicit gradients and model-local
random keys for built-in initializers and dropout. The same seed reproduces the sequence
on the same backend. The underlying weight columns are accessible through
`model.perceptrons[layer][neuron]["w"]`.

Use `step()` for compiled training with built-in activations, gradients and optimizers.
It returns the predictions from before the update and clears the forward caches.
The first step can include compilation time. For custom functions or to inspect
intermediate values, use `forward()` followed by `backward()`. Updates are evaluated
each step to bound the size of the lazy computation graph.

## Checkpoints and conversion

`model.save(path)` stores parameters in the same JSON format across backends.
Use `N.load(path, backend="mlx_gpu", seed=42)` to load existing weights.
Saving omits optimizer history, the tokenizer and random state. Switching with
`model.backend("mlx_cpu")` clears optimizer history, forward caches and the random stream.
Allow float32 tolerance when comparing predictions across backends.

Run `.venv-mlx/bin/python -m unittest discover -s tests` to include the MLX tests.
