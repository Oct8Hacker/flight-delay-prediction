"""Plot development-only sensitivity checks for the decision tree and PCA."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score

from flightdelay.benchmark import load_development, settings_path, training_folds
from flightdelay.config import load_config
from flightdelay.models.registry import build_model


VARIANCE_TARGETS = (0.80, 0.90, 0.95)
CHECKPOINT_COLORS = ("#17678a", "#a74d16")


def _params(name, checkpoint):
    return json.loads(settings_path(name, checkpoint).read_text(encoding="utf-8"))


def _ap(model, predictors, labels):
    return average_precision_score(labels, model.predict_proba(predictors)[:, 1])


def tree_diagnostics(train, valid, y_train, y_valid, params):
    tree = build_model("decision_tree", params, seed=0)
    transform = tree["preprocess"]
    x_train = transform.fit_transform(train)
    x_valid = transform.transform(valid)
    classifier = tree["model"]
    depth = params["max_depth"]
    alpha = params["ccp_alpha"]

    def fit_score(**overrides):
        model = clone(classifier).set_params(**overrides).fit(x_train, y_train)
        return _ap(model, x_valid, y_valid), model.get_n_leaves()

    depths = sorted({3, 6, 9, 12, depth})
    depth_scores = [fit_score(max_depth=value)[0] for value in depths]
    unpruned = clone(classifier).set_params(ccp_alpha=0)
    path = unpruned.cost_complexity_pruning_path(x_train, y_train).ccp_alphas
    positive = path[(path > 0) & (path <= 0.001)]
    indices = np.linspace(0, len(positive) - 1, num=min(6, len(positive)), dtype=int)
    alphas = sorted({0.0, alpha, *positive[indices]})
    pruning_scores, leaves = zip(*(fit_score(ccp_alpha=value) for value in alphas))
    return depths, depth_scores, alphas, pruning_scores, leaves


def pca_diagnostics(train, valid, y_train, y_valid, params):
    transform = build_model("pca_logreg", params, seed=0)["preprocess"]
    x_train = transform.fit_transform(train)
    x_valid = transform.transform(valid)
    classifier = build_model("logreg", params, seed=0)["model"]
    baseline = _ap(clone(classifier).fit(x_train, y_train), x_valid, y_valid)

    pca = PCA(svd_solver="covariance_eigh").fit(x_train)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components = [np.searchsorted(cumulative, target, side="right") + 1 for target in VARIANCE_TARGETS]
    train_pcs, valid_pcs = pca.transform(x_train), pca.transform(x_valid)
    scores = []
    for n in components:
        model = clone(classifier).fit(train_pcs[:, :n], y_train)
        scores.append(_ap(model, valid_pcs[:, :n], y_valid))
    return cumulative, components, scores, baseline


def _plot_tree(axes, checkpoint, color, params, results):
    depths, depth_scores, alphas, pruning_scores, _ = results
    for axis, values, scores, selected in (
        (axes[0], depths, depth_scores, params["max_depth"]),
        (axes[1], alphas, pruning_scores, params["ccp_alpha"]),
    ):
        axis.plot(values, scores, "o-", color=color, linewidth=1.8, markersize=4)
        axis.scatter(selected, scores[values.index(selected)], marker="*", s=135, color="#252a32",
                     zorder=3, label="Selected setting")
        axis.grid(axis="y", alpha=0.25)
        axis.legend(frameon=False, fontsize=8)
    axes[0].set(title=f"{checkpoint:g}h · depth", xlabel="Maximum depth", ylabel="April validation PR-AUC")
    axes[0].set_xticks(depths)
    axes[1].set(title=f"{checkpoint:g}h · pruning", xlabel="Cost-complexity α",
                ylabel="April validation PR-AUC", xscale="symlog")
    axes[1].set_xscale("symlog", linthresh=1e-6)


def _plot_pca(spectrum, comparison, checkpoint, color, results):
    cumulative, components, scores, baseline = results
    spectrum.plot(np.arange(1, len(cumulative) + 1), 100 * cumulative, color=color, linewidth=2,
                  label=f"{checkpoint:g}h")
    spectrum.scatter(components, 100 * cumulative[np.asarray(components) - 1], color=color, s=22)
    labels = [f"{n} PCs\n({target:.0%})" for n, target in zip(components, VARIANCE_TARGETS)]
    comparison.plot(labels, scores, "o-", color=color, label="With PCA")
    comparison.axhline(baseline, linestyle="--", color="#252a32", label="Without PCA")
    comparison.set(title=f"{checkpoint:g}h · logistic regression", ylabel="April validation PR-AUC")
    comparison.grid(axis="y", alpha=0.25)
    comparison.legend(frameon=False, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, help="Directory with the two checkpoint Parquets")
    args = parser.parse_args()
    cfg = load_config()
    if args.features_dir is not None:
        cfg = replace(cfg, paths={**cfg.paths, "processed": args.features_dir.resolve()})
    output = cfg.paths["reports"] / "figures"
    output.mkdir(parents=True, exist_ok=True)

    tree_fig = Figure(figsize=(10, 6.6), layout="constrained")
    tree_fig.suptitle("Decision-tree depth and pruning")
    tree_axes = tree_fig.subplots(len(cfg.checkpoint_hours), 2, squeeze=False)
    pca_fig = Figure(figsize=(10, 6.2), layout="constrained")
    pca_fig.suptitle("PCA explained variance and validation performance")
    layout = pca_fig.add_gridspec(len(cfg.checkpoint_hours), 2)
    spectrum = pca_fig.add_subplot(layout[:, 0])
    spectrum.set(xlabel="Number of principal components", ylabel="Cumulative variance (%)",
                 ylim=(0, 103), title="Explained variance on training flights")
    spectrum.grid(axis="y", alpha=0.25)

    for i, (checkpoint, color) in enumerate(zip(cfg.checkpoint_hours, CHECKPOINT_COLORS)):
        print(f"Loading development rows for {checkpoint:g}h", flush=True)
        frame, splits, features = load_development(cfg, checkpoint, tune=True)
        train_idx, valid_idx = training_folds("decision_tree", frame, splits, cfg, seed=0).folds[-1]
        train, valid = frame.iloc[train_idx], frame.iloc[valid_idx]
        data = train[features], valid[features], train["late"], valid["late"]
        print(f"{checkpoint:g}h: {len(train):,} training, {len(valid):,} validation flights", flush=True)

        params = _params("decision_tree", checkpoint)
        tree = tree_diagnostics(*data, params)
        _plot_tree(tree_axes[i], checkpoint, color, params, tree)
        depths, depth_scores, alphas, pruning_scores, leaves = tree
        print(f"Depth and PR-AUC: {list(zip(depths, depth_scores))}", flush=True)
        print(f"Alpha, PR-AUC and leaves: {list(zip(alphas, pruning_scores, leaves))}", flush=True)

        pca = pca_diagnostics(*data, _params("logreg", checkpoint))
        _plot_pca(spectrum, pca_fig.add_subplot(layout[i, 1]), checkpoint, color, pca)
        print(f"PCA components: {pca[1]}; PR-AUC: {pca[2]}; without PCA: {pca[3]:.6f}", flush=True)
        del frame, train, valid, data

    spectrum.legend(frameon=False)
    tree_fig.savefig(output / "dt_pruning_curve.png", dpi=170)
    pca_fig.savefig(output / "pca_explained_variance.png", dpi=170)


if __name__ == "__main__":
    main()
