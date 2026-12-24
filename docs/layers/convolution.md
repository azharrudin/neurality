# Convolution, pooling and flattening

Call `fit(x, y)` before adding image layers. It records the sample shape and stores the data.
The batch size may change between calls. Use a 4D batch even for one grayscale image,
for example `(1, 28, 28, 1)`. The default layout is `(batch, height, width, channels)`.
For `(batch, channels, height, width)`, pass `data_format="channels_first"` to each
convolution and pooling layer.

## Classify horizontal and vertical bars

This example creates four 8×8 images. Each label gives the orientation of the bar.
The reported losses measure how well the model fits these four training images.

```python
import numpy as np
from lib.neurality import Neurality as N

np.random.seed(7)
x = np.zeros((4, 8, 8, 1))
x[0, 2:4, :, 0] = 1
x[1, 4:6, :, 0] = 1
x[2, :, 2:4, 0] = 1
x[3, :, 4:6, 0] = 1
y = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])

model = N().fit(x, y)
model.conv2d(8, 3, padding="same", activation_function=N.Activations.relu,
             initialization=N.Initializations.kaiming)
model.max_pooling2d(2)                   # (4, 4, 4, 8)
model.average_pooling2d(2)               # (4, 2, 2, 8)
model.flatten()                          # (4, 32)
model.dense(2, N.Activations.softmax)    # (4, 2)
model.optimizer(N.Optimizers.Adam(learning_rate=0.01))

print(N.Loss.loss_cce(model.forward(x), y))
for _ in range(50):
    model.step(x, y, N.Gradients.gradient_cce)
prediction = model.eval().forward(x)
print(N.Loss.loss_cce(prediction, y))
print(prediction.argmax(axis=1))
```

## Conv2D

```python
model.conv2d(
    filters, kernel_size, strides=(1, 1), padding="valid",
    data_format="channels_last", dilation_rate=(1, 1), groups=1,
    activation_function=None, derivative=None, use_bias=True, bias=0,
    initialization=None, kernel_regularizer=None, bias_regularizer=None,
    activity_regularizer=None, kernel_constraint=None, bias_constraint=None,
)
```

- Each of the `filters` output channels uses a learned kernel. The weight shape is
  `(kernel_height, kernel_width, input_channels // groups, filters)`. Each group uses
  a separate consecutive block of input and output channels. Both counts must be
  divisible by `groups`.
- Window sizes, strides and dilation rates accept a positive integer or a pair in
  height and width order. A dilation above one requires unit strides.
- `"valid"` uses only complete windows. `"same"` returns the input size divided by
  stride, rounded up. Convolution uses zero padding. Odd extra padding goes on the
  bottom or right.
- The default activation is linear. Built-in activations resolve their own derivatives.
  A custom activation requires its derivative. Softmax acts across filters at each location.
- The default initializer uses Glorot normal. Kaiming is available for ReLU.
  A custom initializer receives `(fan_in, fan_out)` and returns one vector per call
  of length `kernel_height * kernel_width * input_channels // groups`.
- The optional bias is a scalar initial value shared by all filters. Each filter learns
  its own bias. The three [regularizers](dense.md#dense-regularization) follow the dense
  conventions. Activity penalties sum over spatial positions and divide by batch size.
- Constraints are callables applied after the optimizer update. Each must return
  a finite tensor of the same shape. For NumPy, `kernel_constraint=lambda w: np.maximum(w, 0)`
  enforces nonnegative weights. Custom constraints, activations and derivatives cannot
  be saved. Built-in activations, regularizers, weights and image geometry round-trip
  through `save()` and `load()`.

## Pooling and flattening

```python
model.max_pooling2d(pool_size=(2, 2), strides=None, padding="valid", data_format="channels_last")
model.average_pooling2d(pool_size=(2, 2), strides=None, padding="valid", data_format="channels_last")
model.flatten()
```

Pooling works independently on each channel. Strides default to the pool size. Both
pooling operations exclude padding from the reduction. Max pooling sends the gradient
to the first maximum in row-major order. Average pooling divides it among valid pixels.
Overlapping windows accumulate their gradients.

`flatten()` preserves the batch axis and combines the remaining axes in their current order.
Use it before a dense classifier. The four layers support Python, NumPy and MLX.
Models with these layers use eager execution on the selected MLX device.
