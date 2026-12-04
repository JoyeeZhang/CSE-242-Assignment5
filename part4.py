import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from ctg_data import LABELS, load_ctg, split_ctg
from gmm import membership_entropy
from neural_network import NeuralNetwork, train_network
from part2 import select_gmm


CLASS_IDS = np.arange(len(LABELS))
GROUP_NAMES = ("Low", "Medium", "High")
SEEDS = tuple(range(10))
MODELS = {
    "logistic": "Logistic regression",
    "nn_raw": "NN: original features",
    "nn_gmm": "NN: GMM memberships",
    "nn_combined": "NN: original + GMM",
}
COLORS = ("0.35", "tab:blue", "tab:orange", "tab:green")
METRICS = ("macro_f1", "normal_recall", "suspect_recall", "pathologic_recall",
           "suspect_precision")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def model_inputs(splits, gmm):
    """Build three input representations and retain the raw posterior vectors."""
    posterior = tuple(gmm.predict_proba(x) for x in splits)
    scaler = StandardScaler().fit(posterior[0])
    membership = tuple(scaler.transform(prob) for prob in posterior)
    return {
        "nn_raw": splits,
        "nn_gmm": membership,
        "nn_combined": tuple(np.column_stack((x, r)) for x, r in zip(splits, membership)),
    }, posterior


def fit_classifiers(inputs, y_train, y_val):
    """Fit the baseline and checkpoint each neural network on validation macro-F1."""
    predictions = {}
    x_train, x_val, x_test = inputs["nn_raw"]
    baseline = LogisticRegression(C=1.0, max_iter=1000).fit(x_train, y_train)
    baseline_f1 = f1_score(y_val, baseline.predict(x_val), average="macro")
    predictions["logistic"] = [("", "", baseline_f1, baseline.predict(x_test))]

    for name, (x_train, x_val, x_test) in inputs.items():
        runs = []
        for seed in SEEDS:
            network = NeuralNetwork(x_train.shape[1], n_classes=len(LABELS), seed=seed)
            history, epoch = train_network(network, x_train, y_train, x_val, y_val, seed=seed)
            val_f1 = history[epoch - 1]["validation_macro_f1"]
            runs.append((seed, epoch, val_f1, network.predict(x_test)))
        predictions[name] = runs
    return predictions


def summarize_models(predictions, y_test, output):
    per_seed, summary, confusion_rows = [], [], []
    mean_confusions = {}
    for name, runs in predictions.items():
        rows, matrices = [], []
        for seed, epoch, validation_f1, predicted in runs:
            counts = confusion_matrix(y_test, predicted, labels=CLASS_IDS)
            matrices.append(counts)
            recall = counts.diagonal() / counts.sum(axis=1)
            suspect_predictions = counts[:, 1].sum()
            rows.append({
                "model": name,
                "seed": seed,
                "checkpoint_epoch": epoch,
                "validation_macro_f1": validation_f1,
                "macro_f1": f1_score(y_test, predicted, average="macro"),
                "normal_recall": recall[0],
                "suspect_recall": recall[1],
                "pathologic_recall": recall[2],
                "suspect_precision": counts[1, 1] / suspect_predictions if suspect_predictions else 0,
            })
        per_seed.extend(rows)
        for metric in METRICS:
            values = [row[metric] for row in rows]
            summary.append({"model": name, "metric": metric, "runs": len(values),
                            "mean": np.mean(values),
                            "seed_sd": np.std(values, ddof=1) if len(values) > 1 else ""})
        mean_counts = np.mean(matrices, axis=0)
        mean_confusions[name] = mean_counts / mean_counts.sum(axis=1, keepdims=True)
        for (actual, predicted), count in np.ndenumerate(mean_counts):
            confusion_rows.append({"model": name, "actual": LABELS[actual],
                                   "predicted": LABELS[predicted], "mean_count": count,
                                   "true_class_fraction": mean_confusions[name][actual, predicted]})

    # Compare the added membership features against the original-input network at matched seeds.
    raw = {row["seed"]: row for row in per_seed if row["model"] == "nn_raw"}
    combined = {row["seed"]: row for row in per_seed if row["model"] == "nn_combined"}
    deltas = [{"seed": seed, **{metric: combined[seed][metric] - raw[seed][metric]
                              for metric in METRICS}} for seed in SEEDS]
    write_csv(output / "model_metrics_by_seed.csv", per_seed)
    write_csv(output / "model_summary.csv", summary)
    write_csv(output / "paired_gmm_effect.csv", deltas)
    write_csv(output / "confusion_matrices.csv", confusion_rows)
    return summary, mean_confusions


def ambiguity_errors(predictions, y_test, groups):
    rows = []
    classes = [("All", np.ones(len(y_test), dtype=bool))]
    classes.extend((label, y_test == index) for index, label in enumerate(LABELS))
    for name, runs in predictions.items():
        mistakes = np.stack([predicted != y_test for _, _, _, predicted in runs])
        for class_name, class_mask in classes:
            for group, group_name in enumerate(GROUP_NAMES):
                included = class_mask & (groups == group)
                count = int(included.sum())
                rates = mistakes[:, included].mean(axis=1) if count else np.array([])
                rows.append({"model": name, "true_class": class_name, "ambiguity": group_name,
                             "test_count": count, "mean_error": rates.mean() if count else np.nan,
                             "seed_sd": rates.std(ddof=1) if len(rates) > 1 else np.nan})
    return rows


def plot_ambiguity(rows, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    x = np.arange(len(GROUP_NAMES))
    for axis, class_name in zip(axes.flat, ("All", *LABELS)):
        for (name, display), color in zip(MODELS.items(), COLORS):
            selected = [row for row in rows if row["model"] == name and row["true_class"] == class_name]
            rates = np.array([row["mean_error"] for row in selected])
            spread = np.array([row["seed_sd"] for row in selected])
            # Keep error bars inside the range of possible error rates.
            error = None if name == "logistic" else np.minimum(spread, [rates, 1 - rates])
            axis.errorbar(x, rates, yerr=error, label=display, color=color, marker="o", capsize=3)
        axis.set_title("All recordings" if class_name == "All" else class_name)
        axis.set_xticks(x, labels=[f"{row['ambiguity']}\n(n={row['test_count']})" for row in selected])
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.set_ylim(bottom=0)
    axes[0, 0].legend(fontsize=8)
    fig.supylabel("Test error rate")
    fig.supxlabel("GMM membership ambiguity")
    fig.savefig(output / "part4_error_by_ambiguity.png", dpi=180)
    plt.close(fig)


def plot_confusions(matrices, output):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.4), layout="constrained")
    for axis, (name, display) in zip(axes.flat, MODELS.items()):
        matrix = matrices[name]
        color = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        for (row, col), fraction in np.ndenumerate(matrix):
            axis.text(col, row, f"{fraction:.1%}", ha="center", va="center",
                      color="white" if fraction > 0.55 else "black")
        axis.set_title(display)
        axis.set_xticks(CLASS_IDS, labels=LABELS)
        axis.set_yticks(CLASS_IDS, labels=LABELS)
    fig.supxlabel("Predicted label")
    fig.supylabel("Expert label")
    fig.colorbar(color, ax=axes, label="Fraction within expert label",
                 format=PercentFormatter(1))
    fig.savefig(output / "part4_confusion_matrices.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use a local copy of the official UCI CSV.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "part4")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    features, labels = load_ctg(args.data)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = split_ctg(features, labels - 1)
    component_count, fits, _ = select_gmm(x_train, x_val)
    gmm = fits[component_count][0]
    inputs, posterior = model_inputs((x_train, x_val, x_test), gmm)
    _, validation_posterior, test_posterior = posterior
    cutoffs = np.quantile(membership_entropy(validation_posterior), [1 / 3, 2 / 3])
    groups = np.searchsorted(cutoffs, membership_entropy(test_posterior), side="left")

    predictions = fit_classifiers(inputs, y_train, y_val)
    summary, matrices = summarize_models(predictions, y_test, args.output)
    subgroups = ambiguity_errors(predictions, y_test, groups)
    write_csv(args.output / "ambiguity_errors.csv", subgroups)
    plot_ambiguity(subgroups, args.output)
    plot_confusions(matrices, args.output)

    setup = {"gmm_components": component_count, "gmm_seed": gmm.seed,
             "validation_entropy_cutoffs_nats": cutoffs.tolist(),
             "test_ambiguity_counts": np.bincount(groups, minlength=len(GROUP_NAMES)).tolist(),
             "test_class_counts": np.bincount(y_test, minlength=len(LABELS)).tolist(),
             "network_seeds": list(SEEDS)}
    (args.output / "experiment_setup.json").write_text(
        json.dumps(setup, indent=2) + "\n", encoding="utf-8"
    )
    for row in summary:
        if row["metric"] in ("macro_f1", "suspect_recall"):
            spread = f" +/- {row['seed_sd']:.4f}" if row["seed_sd"] != "" else ""
            print(f"{MODELS[row['model']]} {row['metric']}: {row['mean']:.4f}{spread}")
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
