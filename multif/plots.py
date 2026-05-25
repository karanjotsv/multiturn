import os
from collections import defaultdict

import altair as alt
import numpy as np
import pandas as pd


CATEGORIES = ["pass", "fail", "forgetting", "interference", "miscellaneous"]

PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")


def save_chart(chart, filename):
    """save an altair chart to plots/<filename>.html."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, f"{filename}.html")
    chart.save(path)
    print(f"saved: {path}")


def save_summary(text, filename):
    """save a text summary to plots/<filename>.txt."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, f"{filename}.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"saved: {path}")


def _pairs_to_frame(pairs, normalize, by_group=False):
    """
    convert pairs dict to a dataframe for heatmap plotting.

    args:
        pairs: one entry from constraint_pair_analysis() e.g. pairs["interference"].
        normalize: if true, value = failures / appearances.
        by_group: if true, aggregate to group level (part before the colon).
    returns:
        pd.DataFrame with columns [t0, new, value, failures, appearances].
    """

    failures = pairs["failures"]
    appearances = pairs["appearances"]

    # aggregate to group level if requested
    if by_group:
        agg_failures = defaultdict(int)
        agg_appearances = defaultdict(int)
        for (c0, c_new), count in failures.items():
            key = (c0.split(":")[0], c_new.split(":")[0])
            agg_failures[key] += count
        for (c0, c_new), count in appearances.items():
            key = (c0.split(":")[0], c_new.split(":")[0])
            agg_appearances[key] += count
        failures = dict(agg_failures)
        appearances = dict(agg_appearances)

    rows = []
    for pair, app_count in appearances.items():
        fail_count = failures.get(pair, 0)
        value = fail_count / app_count if normalize and app_count > 0 else float(fail_count)
        rows.append({"t0": pair[0], "new": pair[1], "value": value, "failures": fail_count, "appearances": app_count})

    df = pd.DataFrame(rows)

    # fill missing (t0, new) combinations with zeros so both axes are symmetric
    all_labels = sorted(set(df["t0"].tolist() + df["new"].tolist()))
    existing = set(zip(df["t0"], df["new"]))
    fill_rows = [
        {"t0": t0, "new": new, "value": 0.0, "failures": 0, "appearances": 0}
        for t0 in all_labels for new in all_labels if (t0, new) not in existing
    ]
    if fill_rows:
        df = pd.concat([df, pd.DataFrame(fill_rows)], ignore_index=True)

    return df


def plot_pair_heatmap(pairs, label, normalize=False, by_group=False, width=None, height=None):
    """
    plot a failure pair heatmap at constraint or group level.

    args:
        pairs: one entry from constraint_pair_analysis() e.g. pairs["interference"].
        label: "interference" or "forgetting".
        normalize: if true, show failure rate; if false, show raw failure count.
        by_group: if true, aggregate to group level.
        width: chart width in pixels.
        height: chart height in pixels.
    returns:
        altair chart.
    """

    df = _pairs_to_frame(pairs, normalize, by_group=by_group)
    if df.empty:
        raise ValueError(f"no data for {label} pairs")

    level = "group" if by_group else "constraint"
    value_title = "failure rate" if normalize else "failure count"
    w = width or (400 if by_group else 500)
    h = height or (300 if by_group else 400)
    labels = sorted(set(df["t0"].tolist() + df["new"].tolist()))
    color_scale = alt.Scale(scheme="blues", domain=[0.0, 1.0]) if normalize else alt.Scale(scheme="blues")

    return (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("new:N", title=f"new {level} (introduced this turn)", sort=labels),
            y=alt.Y("t0:N", title=f"t0 {level} (carried forward)", sort=labels),
            color=alt.Color("value:Q", title=value_title, scale=color_scale),
            tooltip=[
                alt.Tooltip("t0:N", title=f"t0 {level}"),
                alt.Tooltip("new:N", title=f"new {level}"),
                alt.Tooltip("failures:Q", title="failures"),
                alt.Tooltip("appearances:Q", title="appearances"),
                alt.Tooltip("value:Q", title=value_title, format=".3f" if normalize else ".0f"),
            ],
        )
        .properties(
            width=w, height=h,
            title=f"{label}: {'failure rate' if normalize else 'failure count'} ({level} level)",
        )
    )


def plot_drift_histogram(df, categories=None, rep="sparse", bins=20, normalize=True, width=250, height=200):
    """
    plot side-by-side cosine similarity histograms across turn pairs.

    args:
        df: output of compute_drift().
        categories: categories to include, defaults to all.
        rep: "sparse" or "dense", used in the title.
        bins: number of histogram bins.
        normalize: if true, bars show fraction of category total.
        width: width per subplot in pixels.
        height: height per subplot in pixels.
    returns:
        altair chart with three horizontal subplots (t0→t1, t1→t2, t0→t2).
    """

    cats = categories if categories is not None else CATEGORIES
    df = df[df["category"].isin(cats)].copy()

    color_scale = alt.Scale(
        domain=["pass", "fail", "forgetting", "interference", "miscellaneous"],
        range=["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"],
    )

    def precompute(field):
        all_vals = df[field].dropna().values
        bin_edges = np.linspace(all_vals.min(), all_vals.max(), bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        rows = []
        for cat in cats:
            vals = df.loc[df["category"] == cat, field].dropna().values
            counts, _ = np.histogram(vals, bins=bin_edges)
            total = counts.sum() if normalize else 1
            for center, count in zip(bin_centers, counts):
                rows.append({"bin": round(float(center), 4), "category": cat,
                             "value": count / total if total > 0 else 0.0, "count": int(count)})
        return pd.DataFrame(rows)

    y_title = "fraction of category" if normalize else "count"

    def make_hist(field, title):
        return (
            alt.Chart(precompute(field))
            .mark_bar(opacity=0.8)
            .encode(
                x=alt.X("bin:O", title="cosine similarity", axis=alt.Axis(labelAngle=-45, tickCount=6)),
                y=alt.Y("value:Q", title=y_title),
                color=alt.Color("category:N", scale=color_scale, legend=alt.Legend(title="category")),
                xOffset=alt.XOffset("category:N", sort=cats),
                tooltip=[
                    alt.Tooltip("category:N"),
                    alt.Tooltip("bin:Q", title="bin center", format=".3f"),
                    alt.Tooltip("count:Q", title="count"),
                    alt.Tooltip("value:Q", title=y_title, format=".3f"),
                ],
            )
            .properties(width=width, height=height, title=title)
        )

    label = "sparse (activation)" if rep == "sparse" else "dense (hidden)"
    return (
        (make_hist("sim_t0_t1", f"t0 → t1  ({label})") | make_hist("sim_t0_t2", f"t0 → t2  ({label})"))
        &
        (make_hist("sim_t1_t2", f"t1 → t2  ({label})"))
    )


def plot_separation(df, x_domain=None, y_domain=None, width=300, height=300):
    """
    3x2 grid of pca scatter plots; rows=turns (t0,t1,t2), columns=rep (sparse,dense).
    all subplots share the same axis limits.

    args:
        df: output of compute_separation().
        x_domain: [min, max] for pc1 axis, shared across all subplots.
        y_domain: [min, max] for pc2 axis, shared across all subplots.
        width: width per subplot in pixels.
        height: height per subplot in pixels.
    returns:
        altair chart.
    """
    color_scale = alt.Scale(
        domain=["pass", "fail", "forgetting", "interference", "miscellaneous"],
        range=["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"],
    )

    def make_scatter(turn, rep):
        sub = df[(df["turn"] == turn) & (df["rep"] == rep)].copy()
        explained = sub["explained_var"].iloc[0]
        pc1_label = f"pc1 ({explained[0]*100:.1f}%)"
        pc2_label = f"pc2 ({explained[1]*100:.1f}%)"
        label = "sparse (activations)" if rep == "sparse" else "dense (hidden)"

        x_enc = alt.X("pc1:Q", title=pc1_label,
                       scale=alt.Scale(domain=x_domain) if x_domain else alt.Scale())
        y_enc = alt.Y("pc2:Q", title=pc2_label,
                       scale=alt.Scale(domain=y_domain) if y_domain else alt.Scale())

        return (
            alt.Chart(sub)
            .mark_circle(size=30, opacity=0.6)
            .encode(
                x=x_enc,
                y=y_enc,
                color=alt.Color("category:N", scale=color_scale, legend=alt.Legend(title="category")),
                tooltip=[
                    alt.Tooltip("conv_root:N", title="conversation"),
                    alt.Tooltip("category:N"),
                    alt.Tooltip("pc1:Q", format=".3f"),
                    alt.Tooltip("pc2:Q", format=".3f"),
                ],
            )
            .properties(width=width, height=height, title=f"t{turn}: {label}")
        )

    # build 3x2 grid: rows=turns, columns=reps
    rows = []
    for turn in [0, 1, 2]:
        row = make_scatter(turn, "sparse") | make_scatter(turn, "dense")
        rows.append(row)

    return rows[0] & rows[1] & rows[2]


def plot_trajectory(df, rep="sparse", explained=None, categories=None, width=500, height=500):
    """
    scatter plot with arrows showing t0→t1→t2 trajectories per conversation.

    args:
        df: output of compute_trajectory().
        rep: "sparse" or "dense", used in the title.
        explained: pca explained variance ratios [pc1, pc2].
        categories: categories shown, used in the title.
        width: chart width in pixels.
        height: chart height in pixels.
    returns:
        altair chart.
    """
    color_scale = alt.Scale(
        domain=["pass", "fail", "forgetting", "interference", "miscellaneous"],
        range=["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#8c564b"],
    )

    pc1_label = f"pc1 ({explained[0]*100:.1f}%)" if explained is not None else "pc1"
    pc2_label = f"pc2 ({explained[1]*100:.1f}%)" if explained is not None else "pc2"
    label = "sparse (activations)" if rep == "sparse" else "dense (hidden)"

    # build arrow segments: one row per (conv_root, turn→turn+1)
    rows = []
    for conv_id, group in df.groupby("conv_root"):
        group = group.sort_values("turn")
        cat = group["category"].iloc[0]
        turns = group.set_index("turn")
        for t_from, t_to in [(0, 1), (1, 2)]:
            if t_from in turns.index and t_to in turns.index:
                rows.append({
                    "conv_root": conv_id,
                    "category":  cat,
                    "x":  turns.loc[t_from, "pc1"],
                    "y":  turns.loc[t_from, "pc2"],
                    "x2": turns.loc[t_to,   "pc1"],
                    "y2": turns.loc[t_to,   "pc2"],
                    "segment": f"t{t_from}→t{t_to}",
                })

    arrow_df = pd.DataFrame(rows)

    # arrow lines
    arrows = (
        alt.Chart(arrow_df)
        .mark_line(opacity=0.4, strokeWidth=1)
        .encode(
            x=alt.X("x:Q", title=pc1_label),
            y=alt.Y("y:Q", title=pc2_label),
            x2=alt.X2("x2:Q"),
            y2=alt.Y2("y2:Q"),
            color=alt.Color("category:N", scale=color_scale, legend=None),
            detail="conv_root:N",
        )
    )

    # scatter points per turn (t0=circle, t1=square, t2=triangle)
    shape_map = alt.Scale(domain=[0, 1, 2], range=["circle", "square", "triangle-up"])

    points = (
        alt.Chart(df)
        .mark_point(size=60, opacity=0.8, filled=True)
        .encode(
            x=alt.X("pc1:Q", title=pc1_label),
            y=alt.Y("pc2:Q", title=pc2_label),
            color=alt.Color("category:N", scale=color_scale, legend=alt.Legend(title="category")),
            shape=alt.Shape("turn:O", scale=shape_map, legend=alt.Legend(title="turn")),
            tooltip=[
                alt.Tooltip("conv_root:N", title="conversation"),
                alt.Tooltip("category:N"),
                alt.Tooltip("turn:O"),
                alt.Tooltip("pc1:Q", format=".3f"),
                alt.Tooltip("pc2:Q", format=".3f"),
            ],
        )
    )

    return (
        (arrows + points)
        .properties(
            width=width,
            height=height,
            title=f"activation trajectories: {label}",
        )
    )






def plot_feature_contrast(df, turns=None, bins=50, width=250, height=200):
    """
    4x3 grid of f-score histograms with normalised y axis (fraction of features).
    rows = (t0 sparse, t0 dense, t1 sparse, t1 dense), columns = three contrasts.

    args:
        df: output of compute_feature_contrast().
        bins: number of histogram bins.
        width: width per subplot in pixels.
        height: height per subplot in pixels.
    returns:
        altair chart.
    """
    contrasts = [
        ("f_pass_vs_interference",       "pass vs interference"),
        ("f_pass_vs_forgetting",         "pass vs forgetting"),
        ("f_interference_vs_forgetting", "interference vs forgetting"),
    ]

    _turns = turns if turns is not None else sorted(df["turn"].unique().tolist())
    row_order = [(t, rep) for t in _turns for rep in ["sparse", "dense"]]

    def make_hist(turn, rep, field, title):
        sub = df[(df["turn"] == turn) & (df["rep"] == rep)][field].values
        n_features = len(sub)
        bin_edges = np.linspace(0, np.percentile(sub, 99), bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        counts, _ = np.histogram(sub, bins=bin_edges)
        fractions = counts / n_features  # normalise to fraction of features
        hist_df = pd.DataFrame({
            "f_score":  bin_centers.round(4),
            "fraction": fractions,
            "count":    counts,
        })

        rep_label = "sparse (activations)" if rep == "sparse" else "dense (hidden)"
        row_title = f"t{turn} {rep_label}: {title}"

        return (
            alt.Chart(hist_df)
            .mark_bar(color="#1f77b4", opacity=0.8)
            .encode(
                x=alt.X("f_score:Q", title="f-score"),
                y=alt.Y("fraction:Q", title="fraction of features", scale=alt.Scale(domain=[0, 1])),
                tooltip=[
                    alt.Tooltip("f_score:Q", format=".3f", title="f-score"),
                    alt.Tooltip("count:Q", title="feature count"),
                    alt.Tooltip("fraction:Q", format=".4f", title="fraction"),
                ],
            )
            .properties(width=width, height=height, title=row_title)
        )

    # build 4x3 grid
    grid_rows = []
    for turn, rep in row_order:
        row = make_hist(turn, rep, contrasts[0][0], contrasts[0][1])
        for field, title in contrasts[1:]:
            row = row | make_hist(turn, rep, field, title)
        grid_rows.append(row)

    result = grid_rows[0]
    for row in grid_rows[1:]:
        result = result & row

    return result
