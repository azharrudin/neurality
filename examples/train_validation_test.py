"""Run from the project root with python -m examples.train_validation_test."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from lib.neurality import Neurality as N


def evaluate(model, x, y):
    prediction = model.eval().forward(x)
    loss = N.Loss.loss_cce(prediction, y)
    accuracy = np.mean(prediction.argmax(axis=1) == y.argmax(axis=1))
    return loss, accuracy


def train(x_train, y_train, x_val, y_val, epochs=100, batch_size=32, patience=5):
    """Train a NumPy classifier with one-hot labels and return the best model."""
    rng = np.random.default_rng(42)
    model = N().fit(x_train, y_train)
    model.dense(32, N.Activations.relu, initialization=N.Initializations.kaiming)
    model.dropout(0.2)
    model.dense(y_train.shape[1], N.Activations.softmax)
    model.optimizer(N.Optimizers.Adam(learning_rate=0.005))

    best_loss = float("inf")
    best_epoch = 0
    with TemporaryDirectory() as directory:
        checkpoint = Path(directory) / "best.json"
        for epoch in range(1, epochs + 1):
            model.train()
            order = rng.permutation(len(x_train))
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                model.step(x_train[batch], y_train[batch], N.Gradients.gradient_cce)

            # Compare both sets with the same weights and dropout disabled.
            train_loss, train_acc = evaluate(model, x_train, y_train)
            val_loss, val_acc = evaluate(model, x_val, y_val)
            print(f"Epoch {epoch:3d}  loss={train_loss:.4f}  acc={train_acc:.1%}  "
                  f"val_loss={val_loss:.4f}  val_acc={val_acc:.1%}")

            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                model.save(checkpoint)
            elif epoch - best_epoch >= patience:
                break

        print(f"Best epoch = {best_epoch}")
        return N.load(checkpoint).eval()


if __name__ == "__main__":
    # Replace this synthetic dataset with your feature matrix and one-hot labels.
    np.random.seed(42)
    rng = np.random.default_rng(42)
    centers = np.array([[-2, 0], [2, 0], [0, 2]])
    labels = np.repeat(np.arange(3), 300)
    x = centers[labels] + rng.normal(size=(len(labels), 2))
    y = np.eye(3)[labels]

    # Split once into 70% training, 15% validation and 15% testing.
    indices = rng.permutation(len(x))
    training, validation, test = np.split(indices, [int(0.7 * len(x)), int(0.85 * len(x))])
    best = train(x[training], y[training], x[validation], y[validation])
    test_loss, test_acc = evaluate(best, x[test], y[test])
    print(f"Test loss={test_loss:.4f}  accuracy={test_acc:.1%}")
