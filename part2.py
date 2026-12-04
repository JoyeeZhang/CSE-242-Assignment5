import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from ctg_data import FEATURES, LABELS, load_ctg, split_ctg
from gmm import DiagonalGMM, membership_entropy


COMPONENT_COUNTS = (2, 4, 6)
SEEDS = tuple(range(8))


def select_gmm(x_train, x_val):
    """Keep the best training restart per K and select K on validation data."""
    trials = []
    fits = {}
    for count in COMPONENT_COUNTS:
        candidates = []
        for seed in SEEDS:
            row = {"components": count, "seed": seed}
            try:
                model = DiagonalGMM(count, seed).fit(x_train)
            except FloatingPointError as error:
                trials.append({**row, "status": str(error)})
                continue
            row.update(
                train_log_likelihood=model.history_[-1],
                validation_log_likelihood=model.score_samples(x_val).mean(),
                iterations=len(model.history_) - 1,
                status="converged" if model.converged_ else "iteration limit",
                best_training_restart=False,
            )
            trials.append(row)
            candidates.append((model, row))
        if not candidates:
            raise RuntimeError(f"Every initialization failed for K={count}.")
        model, winner = max(candidates, key=lambda fit: fit[1]["train_log_likelihood"])
        winner["best_training_restart"] = True
        fits[count] = (model, winner["validation_log_likelihood"])
    selected = max(fits, key=lambda count: fits[count][1])
    return selected, fits, trials


def plot_selection(fits, trials, selected, output):
    fig, (scores, trace) = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for row in trials:
        if "validation_log_likelihood" in row:
            scores.scatter(row["components"], row["validation_log_likelihood"],
                           alpha=0.55, color="tab:blue")
    scores.plot(COMPONENT_COUNTS, [fits[count][1] for count in COMPONENT_COUNTS],
                "o-", color="tab:orange", label="Best training restart")
    scores.set(xlabel="Components", ylabel="Validation log likelihood per recording",
               xticks=COMPONENT_COUNTS)
    scores.legend()

    for count, (model, _) in fits.items():
        trace.plot(model.history_, label=f"K={count}" + (" (selected)" if count == selected else ""))
    trace.set(xlabel="EM iteration", ylabel="Training log likelihood per recording")
    trace.legend()
    fig.savefig(output / "gmm_selection.png", dpi=180)
    plt.close(fig)


def plot_structure(model, x_train, x_val, y_val, output):
    count = model.n_components
    probabilities = model.predict_proba(x_val)
    entropy = membership_entropy(probabilities)
    # This small comparison fits on one thread, avoiding MKL's Windows warning.
    with threadpool_limits(limits=1):
        kmeans = KMeans(n_clusters=count, n_init=len(SEEDS), random_state=42).fit(x_train)
    hard_membership = np.eye(count)[kmeans.predict(x_val)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained", sharey=True)
    for axis, membership, title in zip(
        axes, (probabilities, hard_membership), ("GMM soft membership", "K-means hard assignment")
    ):
        matrix = np.stack([membership[y_val == label].mean(axis=0) for label in (1, 2, 3)])
        color = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for (row, col), fraction in np.ndenumerate(matrix):
            axis.text(col, row, f"{fraction:.0%}", ha="center", va="center",
                      color="white" if fraction > 0.55 else "black")
        axis.set(title=title, xlabel="Component or cluster")
        axis.set_xticks(np.arange(count), labels=np.arange(1, count + 1))
    axes[0].set_yticks(range(len(LABELS)), labels=[
        f"{name} (n={np.sum(y_val == label)})" for label, name in enumerate(LABELS, 1)
    ])
    fig.colorbar(color, ax=axes, label="Mean membership within label")
    fig.savefig(output / "gmm_label_memberships.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 3.1), layout="constrained")
    limit = np.abs(model.means_).max()
    color = axis.imshow(model.means_, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    axis.set_xticks(range(len(FEATURES)), labels=FEATURES, rotation=45, ha="right")
    axis.set_yticks(np.arange(count), labels=[
        f"{index} ({weight:.1%})" for index, weight in enumerate(model.weights_, 1)
    ])
    axis.set_ylabel("GMM component (mixture weight)")
    fig.colorbar(color, ax=axis, label="Mean (training SD units)")
    fig.savefig(output / "gmm_feature_profiles.png", dpi=180)
    plt.close(fig)

    with (output / "gmm_validation_memberships.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["NSP", "entropy_nats", "max_membership", "kmeans_cluster",
                         *[f"gmm_component_{index}" for index in range(1, count + 1)]])
        for label, uncertainty, hard, soft in zip(y_val, entropy, hard_membership, probabilities):
            writer.writerow([label, uncertainty, soft.max(), hard.argmax() + 1, *soft])
    print(f"Mean validation membership entropy: {entropy.mean():.3f} nats")
    print(f"Validation recordings with largest GMM membership below 0.90: "
          f"{(probabilities.max(axis=1) < 0.90).sum()}/{len(y_val)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Use a local copy of the official UCI CSV.")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "part2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    features, labels = load_ctg(args.data)
    (x_train, _), (x_val, y_val), _ = split_ctg(features, labels)
    selected, fits, trials = select_gmm(x_train, x_val)

    columns = ("components", "seed", "train_log_likelihood", "validation_log_likelihood",
               "iterations", "status", "best_training_restart")
    with (args.output / "gmm_runs.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(trials)
    for count, (model, validation_score) in fits.items():
        print(f"K={count}  best training seed={model.seed}  "
              f"train={model.history_[-1]:.4f}  validation={validation_score:.4f}")
    print(f"Selected K={selected} by validation log likelihood.")
    plot_selection(fits, trials, selected, args.output)
    plot_structure(fits[selected][0], x_train, x_val, y_val, args.output)
    print(f"Results saved to {args.output.resolve()}")


if __name__ == "__main__":
    main()
