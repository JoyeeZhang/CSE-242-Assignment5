import numpy as np
from sklearn.metrics import f1_score


class NeuralNetwork:
    def __init__(self, input_size, hidden_size=32, n_classes=3, seed=0):
        rng = np.random.default_rng(seed)
        hidden_limit = np.sqrt(6 / (input_size + hidden_size))
        output_limit = np.sqrt(6 / (hidden_size + n_classes))
        self.parameters = {
            "W1": rng.uniform(-hidden_limit, hidden_limit, (input_size, hidden_size)),
            "b1": np.zeros(hidden_size),
            "W2": rng.uniform(-output_limit, output_limit, (hidden_size, n_classes)),
            "b2": np.zeros(n_classes),
        }

    def _forward(self, x):
        p = self.parameters
        hidden = np.tanh(x @ p["W1"] + p["b1"])
        logits = hidden @ p["W2"] + p["b2"]
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return hidden, log_probabilities

    def predict_proba(self, x):
        _, log_probabilities = self._forward(x)
        return np.exp(log_probabilities)

    def predict(self, x):
        """Return zero-based class indices."""
        _, log_probabilities = self._forward(x)
        return log_probabilities.argmax(axis=1)

    def loss(self, x, y):
        _, log_probabilities = self._forward(x)
        return -log_probabilities[np.arange(len(y)), y].mean()

    def gradients(self, x, y):
        """Return the gradients of mean cross-entropy for a mini-batch."""
        hidden, log_probabilities = self._forward(x)
        output_delta = np.exp(log_probabilities)
        output_delta[np.arange(len(y)), y] -= 1
        output_delta /= len(y)
        hidden_delta = (output_delta @ self.parameters["W2"].T) * (1 - hidden**2)
        return {
            "W1": x.T @ hidden_delta,
            "b1": hidden_delta.sum(axis=0),
            "W2": hidden.T @ output_delta,
            "b2": output_delta.sum(axis=0),
        }

    def train_epoch(self, x, y, learning_rate, batch_size, rng):
        order = rng.permutation(len(y))
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            for name, gradient in self.gradients(x[batch], y[batch]).items():
                self.parameters[name] -= learning_rate * gradient


def train_network(model, x_train, y_train, x_val, y_val, *, seed=0,
                  learning_rate=0.05, batch_size=32, max_epochs=300, patience=40):
    """Train by mini-batch SGD and restore the best validation macro-F1 checkpoint."""
    rng = np.random.default_rng(seed)
    history = []
    best_epoch = 0
    best_f1 = -np.inf
    for epoch in range(1, max_epochs + 1):
        model.train_epoch(x_train, y_train, learning_rate, batch_size, rng)
        val_f1 = f1_score(y_val, model.predict(x_val), average="macro", zero_division=0)
        history.append({
            "epoch": epoch,
            "train_loss": model.loss(x_train, y_train),
            "validation_loss": model.loss(x_val, y_val),
            "validation_macro_f1": val_f1,
        })
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            best_parameters = {name: value.copy() for name, value in model.parameters.items()}
        if epoch - best_epoch >= patience:
            break
    model.parameters = best_parameters
    return history, best_epoch
