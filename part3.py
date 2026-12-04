import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ctg_data import LABELS, load_ctg, split_ctg
from neural_network import NeuralNetwork, train_network


def gradient_check(step=1e-5):
    rng = np.random.default_rng(17)
    x = rng.normal(size=(6, 4))
    y = np.array([0, 1, 2, 0, 2, 1])
    model = NeuralNetwork(input_size=4, hidden_size=5, seed=17)
    analytic = model.gradients(x, y)
    errors = {}
    for name, values in model.parameters.items():
        numerical = np.empty_like(values)
        for index in np.ndindex(values.shape):
            original = values[index]
            values[index] = original + step
            loss_plus = model.loss(x, y)
            values[index] = original - step
            loss_minus = model.loss(x, y)
            values[index] = original
            numerical[index] = (loss_plus - loss_minus) / (2 * step)
        difference = numerical - analytic[name]
        scale = np.linalg.norm(numerical) + np.linalg.norm(analytic[name])
        errors[name] = {
            "parameters_checked": values.size,
            "max_absolute_error": float(np.abs(difference).max()),
            "relative_error": float(np.linalg.norm(difference) / max(scale, 1e-12)),
        }
    if max(error["relative_error"] for error in errors.values()) >= 1e-6:
        raise RuntimeError(f"Finite-difference gradient check failed: {errors}")
    return errors


def tiny_overfit(x_train, y_train):
    rng = np.random.default_rng(19)
    subset = np.concatenate([
        rng.choice(np.flatnonzero(y_train == label), size=4, replace=False)
        for label in range(len(LABELS))
    ])
    x, y = x_train[subset], y_train[subset]
    model = NeuralNetwork(input_size=x.shape[1], seed=19)
    losses = [model.loss(x, y)]
    for _ in range(400):
        model.train_epoch(x, y, learning_rate=0.1, batch_size=len(y), rng=rng)
        losses.append(model.loss(x, y))
    correct = int(np.sum(model.predict(x) == y))
    if correct != len(y) or losses[-1] >= 0.05:
        raise RuntimeError(f"Tiny overfit check failed: {correct}/{len(y)} correct, "
                           f"final loss {losses[-1]:.4f}")
    return losses, correct, len(y)


def save_figures(history, best_epoch, tiny_losses, output):
    epochs = [row["epoch"] for row in history]
    fig, (loss_ax, score_ax) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    loss_ax.plot(epochs, [row["train_loss"] for row in history], label="Training")
    loss_ax.plot(epochs, [row["validation_loss"] for row in history], label="Validation")
    score_ax.plot(epochs, [row["validation_macro_f1"] for row in history], color="tab:green")
    for axis, ylabel in ((loss_ax, "Cross-entropy"), (score_ax, "Validation macro-F1")):
        axis.axvline(best_epoch, color="0.35", linestyle="--", label=f"Selected epoch {best_epoch}")
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.legend()
    fig.savefig(output / "nn_training_curves.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.5, 3.3), layout="constrained")
    axis.semilogy(np.arange(len(tiny_losses)), tiny_losses, color="tab:blue")
    axis.set(xlabel="Gradient updates", ylabel="Cross-entropy", title="12-recording training subset")
    fig.savefig(output / "nn_tiny_overfit.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use a local copy of the official UCI CSV.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "part3")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    features, labels = load_ctg(args.data)
    # NSP codes 1–3 become column indices 0–2 for softmax cross-entropy.
    (x_train, y_train), (x_val, y_val), _ = split_ctg(features, labels - 1)
    errors = gradient_check()
    tiny_losses, correct, tiny_count = tiny_overfit(x_train, y_train)
    model = NeuralNetwork(input_size=x_train.shape[1], n_classes=len(LABELS))
    history, best_epoch = train_network(model, x_train, y_train, x_val, y_val)
    selected = history[best_epoch - 1]

    with (args.output / "nn_training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    summary = {
        "gradient_check": errors,
        "tiny_overfit": {
            "recordings": tiny_count,
            "correct": correct,
            "initial_loss": tiny_losses[0],
            "final_loss": tiny_losses[-1],
        },
        "epochs_completed": len(history),
        "selected_checkpoint": selected,
    }
    (args.output / "nn_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_figures(history, best_epoch, tiny_losses, args.output)
    print(f"Maximum relative gradient error: {max(row['relative_error'] for row in errors.values()):.2e}")
    print(f"Tiny overfit: {correct}/{tiny_count} correct, loss {tiny_losses[0]:.4f} -> {tiny_losses[-1]:.4f}")
    print(f"Selected epoch {best_epoch} of {len(history)}; "
          f"validation macro-F1 {selected['validation_macro_f1']:.4f}")
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
