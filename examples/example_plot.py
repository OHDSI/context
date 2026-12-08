import argparse

import matplotlib.pyplot as plt
import polars as pl


def plot_geometry(data, geometry):
    if data.height == 0:
        raise ValueError("No metrics rows to plot")
    dimensions = sorted(data["embedding_dim"].drop_nulls().unique().to_list())
    negatives = sorted(data["negative_samples"].drop_nulls().unique().to_list())
    if not dimensions or not negatives:
        raise ValueError("Metrics require non-null embedding_dim and negative_samples values")
    if "loss" in data.columns:
        loss_num = data.select(pl.col("loss").cast(pl.Float64, strict=False)).to_series()
        finite_loss = loss_num.filter(loss_num.is_not_null() & loss_num.is_finite())
    else:
        finite_loss = pl.Series([], dtype=pl.Float64)
    has_loss = finite_loss.len() > 0
    fig, axes = plt.subplots(len(negatives), 2 * len(dimensions), squeeze=False, sharex=True,
                             sharey=True, figsize=(5 * len(dimensions), 3 * len(negatives)))
    for row, count in enumerate(negatives):
        for panel, directed in enumerate((True, False)):
            for col, dim in enumerate(dimensions):
                ax = axes[row, panel * len(dimensions) + col]
                loss_ax = ax.twinx() if has_loss else None
                subset = data.filter((pl.col("directed") == directed) & (pl.col("embedding_dim") == dim) &
                                     (pl.col("negative_samples") == count))
                for group in subset.partition_by("experiment_id"):
                    group = group.sort("epoch")
                    x_vals = (
                        list(range(group.height))
                        if group["epoch"].null_count() == group.height
                        else group["epoch"]
                    )
                    label = f"Burn-in {group['burn_in_epochs'][0]}"
                    line, = ax.plot(x_vals, group["mean_rank"], marker="o", label=label)
                    if loss_ax is not None:
                        loss_ax.plot(x_vals, group["loss"].cast(pl.Float64, strict=False), ls="--", color=line.get_color(), label=label + " loss")
                ax.set_title(f"{'Directed' if directed else 'Undirected'}, {dim}D, {count} negatives")
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Mean rank")
                if loss_ax is not None:
                    loss_ax.set_ylabel("Loss")
                    lo_val = float(finite_loss.min())
                    hi_val = float(finite_loss.max())
                    lo = min(0.0, lo_val)
                    hi = max(hi_val, lo + 1e-12)
                    if lo < 0.0 and hi <= 0.0:
                        span = max(abs(lo), 1e-12)
                        lo -= 0.05 * span
                        hi = max(0.0, hi_val + 0.05 * span)
                    elif lo < 0.0:
                        lo -= 0.05 * (hi - lo)
                    loss_ax.set_ylim(lo, hi)
                if subset.height:
                    handles = ax.lines + (loss_ax.lines if loss_ax is not None else [])
                    ax.legend(handles=handles, fontsize="small")
    fig.suptitle(str(geometry if geometry is not None else "unknown").capitalize())
    fig.tight_layout()


def main():
    parser = argparse.ArgumentParser(description="Plot mean rank and loss for each embedding geometry.")
    parser.add_argument("metrics", help="eval_metrics.csv or eval_metrics_main.csv")
    args = parser.parse_args()
    data = pl.read_csv(args.metrics)
    if "geometry" not in data.columns:
        data = data.with_columns(pl.lit("hyperbolic").alias("geometry"))
    else:
        data = data.with_columns(pl.col("geometry").cast(pl.String).fill_null("unknown"))
    for (geometry,), group in data.partition_by(["geometry"], as_dict=True).items():
        plot_geometry(group, geometry)
    plt.show()


if __name__ == "__main__":
    main()
