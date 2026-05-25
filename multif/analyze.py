import os
from collections import defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from scipy.stats import f_oneway

from multif.plots import *


# category definitions based on T0→T1→T2 score trajectory
# pass         : [1, 1, 1]
# fail         : [0, 0, 0]
# forgetting   : [1, 1, 0] held under one new constraint, lost under two
# interference : [1, 0, 0] immediately lost when first new constraint arrived
# miscellaneous: anything else (e.g. recovery, alternating)
CATEGORIES = ["pass", "fail", "forgetting", "interference", "miscellaneous"]


def classify_predictions(multif_results):
    """
    classify t0-introduced constraints by their pass/fail trajectory across turns.

    args:
        multif_results: output of generate.load_multif_results(data_f, turn=0).
    returns:
        {constraint_id -> {category -> {"count": int, "ids": [conv_root, ...]}}}
    """
    classification = {}

    for constraint, turn_map in multif_results.items():

        buckets = {cat: {"count": 0, "ids": []} for cat in CATEGORIES}

        # collect all unique conversation roots across all turns
        all_roots = set()
        for turn_data in turn_map.values():
            for id_list in turn_data.values():
                for sample_id in id_list:
                    # sample_id format: "{conv_root}_{turn_idx}"; drop the suffix
                    root = "_".join(sample_id.split("_")[:-1])
                    all_roots.add(root)

        for root in all_roots:
            # build [t0_score, t1_score, t2_score]
            scores = []
            for t_idx in [0, 1, 2]:
                turn_data = turn_map.get(t_idx, {"pass": [], "fail": []})
                sample_id = f"{root}_{t_idx}"
                scores.append(1 if sample_id in turn_data.get("pass", []) else 0)

            # map score vector to category
            if scores == [1, 1, 1]:
                cat = "pass"
            elif scores == [0, 0, 0]:
                cat = "fail"
            elif scores == [1, 1, 0]:
                cat = "forgetting"
            elif scores == [1, 0, 0]:
                cat = "interference"
            else:
                cat = "miscellaneous"

            buckets[cat]["ids"].append(root)
            buckets[cat]["count"] += 1

        classification[constraint] = buckets

    return classification


def summarize_predictions(classification, by_group=False):
    """
    print and return category counts per constraint or group.

    args:
        classification: output of classify_predictions().
        by_group: if true, aggregate by constraint group (part before the colon).
    returns:
        str: formatted summary table, also printed to stdout.
    """
    if by_group:
        counts_map = defaultdict(lambda: {cat: 0 for cat in CATEGORIES})
        for constraint, buckets in classification.items():
            group = constraint.split(":")[0]
            for cat in CATEGORIES:
                counts_map[group][cat] += buckets[cat]["count"]
        rows = {k: {cat: {"count": v[cat]} for cat in CATEGORIES} for k, v in counts_map.items()}
        label_width = 35
    else:
        rows = classification
        label_width = 45

    header = (
        f"{'group' if by_group else 'constraint':<{label_width}}"
        f" {'pass':>6} {'fail':>6} {'forget':>8} {'interf':>8} {'misc':>6} {'total':>7}"
    )
    lines = [header, "-" * len(header)]

    totals = {cat: 0 for cat in CATEGORIES}

    for key, buckets in sorted(rows.items()):
        total = sum(buckets[cat]["count"] for cat in CATEGORIES)
        lines.append(
            f"{key:<{label_width}}"
            f" {buckets['pass']['count']:>6}"
            f" {buckets['fail']['count']:>6}"
            f" {buckets['forgetting']['count']:>8}"
            f" {buckets['interference']['count']:>8}"
            f" {buckets['miscellaneous']['count']:>6}"
            f" {total:>7}"
        )
        for cat in CATEGORIES:
            totals[cat] += buckets[cat]["count"]

    lines.append("-" * len(header))
    grand_total = sum(totals.values())
    lines.append(
        f"{'TOTAL':<{label_width}}"
        f" {totals['pass']:>6}"
        f" {totals['fail']:>6}"
        f" {totals['forgetting']:>8}"
        f" {totals['interference']:>8}"
        f" {totals['miscellaneous']:>6}"
        f" {grand_total:>7}"
    )

    text = "\n".join(lines)
    print(text)
    return text


def constraint_pair_analysis(predictions_data):
    """
    count appearances and failures for each (t0_constraint, new_constraint) pair.

    args:
        predictions_data: list of dicts loaded from predictions.json.
    returns:
        {"interference": {"failures": ..., "appearances": ...},
         "forgetting":   {"failures": ..., "appearances": ...}}
    """
    flat = {}
    for item in predictions_data:
        flat.update(item)

    by_root = defaultdict(dict)
    for key, val in flat.items():
        root = "_".join(key.rsplit("_", 1)[:-1])
        t = int(key.rsplit("_", 1)[-1])
        by_root[root][t] = val

    interference_failures = defaultdict(int)
    interference_appearances = defaultdict(int)
    forgetting_failures = defaultdict(int)
    forgetting_appearances = defaultdict(int)

    for root, turns in by_root.items():
        if not all(t in turns for t in [0, 1, 2]):
            continue

        ids_t0 = set(turns[0]["reference"]["instruction_id_list"])
        ids_t1 = set(turns[1]["reference"]["instruction_id_list"])
        ids_t2 = set(turns[2]["reference"]["instruction_id_list"])

        new_at_t1 = ids_t1 - ids_t0
        new_at_t2 = ids_t2 - ids_t1

        scores_t0 = turns[0].get("instruction_scores") or {}
        scores_t1 = turns[1].get("instruction_scores") or {}
        scores_t2 = turns[2].get("instruction_scores") or {}

        # t0→t1: count appearances and interference failures
        for c in ids_t0:
            for new_c in new_at_t1:
                interference_appearances[(c, new_c)] += 1
                if scores_t0.get(c, 0) == 1 and scores_t1.get(c, 0) == 0:
                    interference_failures[(c, new_c)] += 1

        # t1→t2: count appearances and forgetting failures
        for c in ids_t0:
            if scores_t1.get(c, 0) == 1:  # only eligible if passed t1
                for new_c in new_at_t2:
                    forgetting_appearances[(c, new_c)] += 1
                    if scores_t2.get(c, 0) == 0:
                        forgetting_failures[(c, new_c)] += 1

    return {
        "interference": {
            "failures": dict(interference_failures),
            "appearances": dict(interference_appearances),
        },
        "forgetting": {
            "failures": dict(forgetting_failures),
            "appearances": dict(forgetting_appearances),
        },
    }


def summarize_pairs(pairs, label):
    """
    print and return all constraint pairs sorted by failure count.

    args:
        pairs: one entry from constraint_pair_analysis() e.g. pairs["interference"].
        label: "interference" or "forgetting", used in the header.
    returns:
        str: formatted table with appear, fail, rate columns.
    """
    failures = pairs["failures"]
    appearances = pairs["appearances"]

    sorted_pairs = sorted(failures.items(), key=lambda x: -x[1])

    header = f"{'t0 constraint':<45} {'new constraint':<45} {'appear':>7} {'fail':>6} {'rate':>7}"
    lines = [f"--- {label} pairs ---", header, "-" * len(header)]

    for (c0, c_new), fail_count in sorted_pairs:
        app_count = appearances.get((c0, c_new), 0)
        rate = fail_count / app_count if app_count > 0 else 0.0
        lines.append(
            f"{c0:<45} {c_new:<45}"
            f" {app_count:>7} {fail_count:>6} {rate:>7.3f}"
        )

    text = "\n".join(lines)
    print(text)
    return text


def load_activations(activations_dir, turns=[0, 1, 2], top_pct=0.1):
    """
    scan activations folder, compute stats on raw activations, preprocess and return.

    preprocessing pipeline:
        sae:    mean pool -> l2 normalise -> keep top top_pct of non-zero features
        dense:  mean pool -> l2 normalise

    stats computed across all conversations per turn and saved to plots/activation_stats.txt.

    args:
        activations_dir: path to folder containing .pt activation files.
        turns: turn indices to load.
        top_pct: fraction of non-zero features to keep after l2 norm (sae only).
    returns:
        {conv_root -> {turn_idx -> {
            "activation":     preprocessed sae tensor [dim],
            "hidden":         preprocessed dense tensor [dim],
            "activation_raw": original sae tensor [seq_len, dim],
            "hidden_raw":     original dense tensor [seq_len, dim],
            "input_ids":      token ids [seq_len],
        }}}
    """

    # discover conv roots from filenames
    files = os.listdir(activations_dir)
    conv_ids = set()
    for f in files:
        root = "_".join(f.replace(".pt", "").rsplit("_", 1)[:-1])
        conv_ids.add(root)

    data = {}
    missing = []

    # raw tensors collected per turn for stats
    raw_sae_by_turn   = defaultdict(list)
    raw_dense_by_turn = defaultdict(list)

    for conv_id in sorted(conv_ids):
        data[conv_id] = {}
        for t in turns:
            path = os.path.join(activations_dir, f"{conv_id}_{t}.pt")
            if not os.path.exists(path):
                missing.append(f"{conv_id}_{t}")
                continue

            obj = torch.load(path, map_location="cpu")
            result = obj["results"][0]

            sae_raw    = result["user_feature_activations"]  # [seq_len, 32768]
            dense_raw  = result["user_hidden_states"]         # [seq_len, 4096]
            input_ids  = result["user_input_ids"]

            # preprocess sae: mean pool -> l2 norm -> top pct
            sae_mean = sae_raw.float().mean(dim=0)
            sae_norm = F.normalize(sae_mean.unsqueeze(0), p=2, dim=1).squeeze(0)
            nonzero_mask = sae_norm > 0
            n_keep = max(1, int(nonzero_mask.sum().item() * top_pct))
            topk_vals, topk_idx = sae_norm.topk(n_keep)
            sae_processed = torch.zeros_like(sae_norm)
            sae_processed[topk_idx] = topk_vals

            # preprocess dense: mean pool -> l2 norm
            dense_mean = dense_raw.float().mean(dim=0)
            dense_processed = F.normalize(dense_mean.unsqueeze(0), p=2, dim=1).squeeze(0)

            data[conv_id][t] = {
                "activation":     sae_processed,
                "hidden":         dense_processed,
                "activation_raw": sae_raw,
                "hidden_raw":     dense_raw,
                "input_ids":      input_ids,
            }

            raw_sae_by_turn[t].append(sae_raw)
            raw_dense_by_turn[t].append(dense_raw)

    if missing:
        print(f"warning: {len(missing)} activation files not found, skipped")

    print(f"loaded {len(data)} conversations from {activations_dir}")
    print(f"loaded {len(data)} conversations from {activations_dir}")

    # compute and save stats across all conversations
    lines_out = []
    for t in turns:
        if not raw_sae_by_turn[t]:
            continue

        lines_out.append(f"=== turn {t} ===")

        sae_tensors   = raw_sae_by_turn[t]
        dense_tensors = raw_dense_by_turn[t]

        # token stats
        seq_lens = np.array([s.shape[0] for s in sae_tensors])
        lines_out.append(f"  tokens per conversation:")
        lines_out.append(f"    mean={seq_lens.mean():.1f}  std={seq_lens.std():.1f}  min={seq_lens.min()}  max={seq_lens.max()}")
        lines_out.append(f"    25th={np.percentile(seq_lens,25):.0f}  50th={np.percentile(seq_lens,50):.0f}  75th={np.percentile(seq_lens,75):.0f}  99th={np.percentile(seq_lens,99):.0f}")

        # sae unique features per conv
        unique_per_conv = np.array([int((s > 0).any(dim=0).sum()) for s in sae_tensors])
        lines_out.append(f"  sae unique features per conv:")
        lines_out.append(f"    mean={unique_per_conv.mean():.1f}  std={unique_per_conv.std():.1f}  min={unique_per_conv.min()}  max={unique_per_conv.max()}")

        # sae feature frequency distribution across conversations
        n_convs = len(sae_tensors)
        feature_freq = torch.stack([(s > 0).any(dim=0).float() for s in sae_tensors]).sum(dim=0)
        lines_out.append(f"  sae feature frequency across {n_convs} conversations:")
        lines_out.append(f"    active in >1%  of convs: {int((feature_freq > n_convs*0.01).sum())}")
        lines_out.append(f"    active in >10% of convs: {int((feature_freq > n_convs*0.10).sum())}")
        lines_out.append(f"    active in >50% of convs: {int((feature_freq > n_convs*0.50).sum())}")
        top5_idx = feature_freq.topk(5).indices.tolist()
        top5_cnt = feature_freq.topk(5).values.tolist()
        lines_out.append(f"    top-5 most frequent features: {list(zip(top5_idx, [int(c) for c in top5_cnt]))}")

        # sae active magnitude (raw)
        all_active_vals = torch.cat([s[s > 0] for s in sae_tensors])
        lines_out.append(f"  sae active magnitude (raw):")
        lines_out.append(f"    mean={all_active_vals.mean():.4f}  std={all_active_vals.std():.4f}  median={all_active_vals.median():.4f}  max={all_active_vals.max():.4f}")

        # sae magnitude percentiles after preprocessing
        after_proc_vals = torch.cat([data[c][t]["activation"][data[c][t]["activation"] > 0]
                                     for c in sorted(data) if t in data[c]])
        after_proc_np = after_proc_vals.numpy()
        lines_out.append(f"  sae magnitude after preprocessing (top_pct={top_pct}):")
        lines_out.append(f"    mean={after_proc_np.mean():.4f}  25th={np.percentile(after_proc_np,25):.4f}  75th={np.percentile(after_proc_np,75):.4f}  99th={np.percentile(after_proc_np,99):.4f}")
        after_proc_counts = [int((data[c][t]["activation"] > 0).sum()) for c in sorted(data) if t in data[c]]
        lines_out.append(f"    non-zero per conv: mean={np.mean(after_proc_counts):.1f}  std={np.std(after_proc_counts):.1f}")

        # dense stats
        dense_means = [s.float().mean(dim=0) for s in dense_tensors]
        dense_mags  = np.array([float(m.abs().mean()) for m in dense_means])
        dense_norms = np.array([float(m.norm()) for m in dense_means])
        dense_vars  = torch.stack(dense_means).var(dim=0).numpy()
        lines_out.append(f"  dense mean magnitude (pooled):    mean={dense_mags.mean():.4f}  std={dense_mags.std():.4f}")
        lines_out.append(f"  dense l2 norm (pooled):           mean={dense_norms.mean():.4f}  std={dense_norms.std():.4f}")
        lines_out.append(f"  dense per-dim variance:           mean={dense_vars.mean():.6f}  std={dense_vars.std():.6f}  max={dense_vars.max():.6f}")
        lines_out.append("")

    stats_text = "\n".join(lines_out)
    print(stats_text)
    save_summary(stats_text, "activation_stats")

    return data


def compute_drift(activations, classification, rep="sparse", categories=None, normalize=True, width=250, height=200):
    """
    compute cosine similarity of mean-pooled user activations across turn pairs.

    args:
        activations: output of load_activations().
        classification: output of classify_predictions().
        rep: "sparse" or "dense".
        categories: categories to plot, defaults to all.
        normalize: if true, histogram bars show fraction of category total.
        width: subplot width in pixels.
        height: subplot height in pixels.
    returns:
        pd.DataFrame with columns [conv_root, category, sim_t0_t1, sim_t1_t2, sim_t0_t2].
    """

    key = "activation" if rep == "sparse" else "hidden"

    # build reverse map: conv_root -> category
    conv_to_cat = {}
    for constraint, buckets in classification.items():
        for cat, info in buckets.items():
            for root in info["ids"]:
                conv_to_cat[root] = cat

    rows = []
    for conv_id, turns in activations.items():
        if not all(t in turns for t in [0, 1, 2]):
            continue
        if conv_id not in conv_to_cat:
            continue

        # mean pool across sequence dimension → [dim]
        v0 = turns[0][key].float()
        v1 = turns[1][key].float()
        v2 = turns[2][key].float()

        rows.append({
            "conv_root": conv_id,
            "category":  conv_to_cat[conv_id],
            "sim_t0_t1": F.cosine_similarity(v0.unsqueeze(0), v1.unsqueeze(0)).item(),
            "sim_t1_t2": F.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item(),
            "sim_t0_t2": F.cosine_similarity(v0.unsqueeze(0), v2.unsqueeze(0)).item(),
        })

    df = pd.DataFrame(rows)

    # plot and save automatically
    chart = plot_drift_histogram(df, categories=categories, rep=rep, normalize=normalize, width=width, height=height)
    suffix = "sparse" if rep == "sparse" else "dense"
    save_chart(chart, f"drift_histogram_{suffix}")

    return df


def compute_separation(activations, classification):
    """
    run pca for both reps across all turns, standardise, and plot a 3x2 grid.
    saves separation.html automatically.

    args:
        activations: output of load_activations().
        classification: output of classify_predictions().
    returns:
        pd.DataFrame with columns [conv_root, category, turn, rep, pc1, pc2].
    """

    # build reverse map: conv_root -> category
    conv_to_cat = {}
    for constraint, buckets in classification.items():
        for cat, info in buckets.items():
            for root in info["ids"]:
                conv_to_cat[root] = cat

    all_rows = []

    for rep, key in [("sparse", "activation"), ("dense", "hidden")]:
        for turn in [0, 1, 2]:
            vectors, conv_ids, categories = [], [], []

            for conv_id, turns in activations.items():
                if turn not in turns:
                    continue
                if conv_id not in conv_to_cat:
                    continue
                v = turns[turn][key].float().numpy()
                vectors.append(v)
                conv_ids.append(conv_id)
                categories.append(conv_to_cat[conv_id])

            X = np.stack(vectors)

            # pca to 2d, standardise so axes have unit variance
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X)
            coords = coords / coords.std(axis=0, keepdims=True)
            explained = pca.explained_variance_ratio_

            for conv_id, cat, (pc1, pc2) in zip(conv_ids, categories, coords):
                all_rows.append({
                    "conv_root":    conv_id,
                    "category":     cat,
                    "turn":         turn,
                    "rep":          rep,
                    "pc1":          float(pc1),
                    "pc2":          float(pc2),
                    "explained_var": explained.tolist(),
                })

    df = pd.DataFrame(all_rows)

    # compute global axis limits across all 6 subplots
    padding = 0.2
    x_domain = [df["pc1"].min() - padding, df["pc1"].max() + padding]
    y_domain = [df["pc2"].min() - padding, df["pc2"].max() + padding]

    chart = plot_separation(df, x_domain=x_domain, y_domain=y_domain)
    save_chart(chart, "separation")

    return df


def compute_trajectory(activations, classification, rep="sparse", categories=None, sample_n=50):
    """
    run pca on all turns combined and compute per-conversation trajectories.

    args:
        activations: output of load_activations().
        classification: output of classify_predictions().
        rep: "sparse" or "dense".
        categories: which categories to include, defaults to all.
        sample_n: number of conversations to sample per category.
    returns:
        pd.DataFrame with columns [conv_root, category, turn, pc1, pc2].
    """

    key = "activation" if rep == "sparse" else "hidden"
    cats = categories if categories is not None else CATEGORIES

    # build reverse map: conv_root -> category
    conv_to_cat = {}
    for constraint, buckets in classification.items():
        for cat, info in buckets.items():
            for root in info["ids"]:
                conv_to_cat[root] = cat

    # collect all vectors across all turns for shared pca space
    all_vectors, all_conv_ids, all_turns, all_categories = [], [], [], []

    for conv_id, turns in activations.items():
        if not all(t in turns for t in [0, 1, 2]):
            continue
        cat = conv_to_cat.get(conv_id)
        if cat not in cats:
            continue
        for t in [0, 1, 2]:
            v = turns[t][key].float().numpy()
            all_vectors.append(v)
            all_conv_ids.append(conv_id)
            all_turns.append(t)
            all_categories.append(cat)

    X = np.stack(all_vectors)

    # fit pca on all turns combined, then standardise so both axes have unit variance
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X)
    coords = coords / coords.std(axis=0, keepdims=True)
    explained = pca.explained_variance_ratio_

    df = pd.DataFrame({
        "conv_root": all_conv_ids,
        "category":  all_categories,
        "turn":      all_turns,
        "pc1":       coords[:, 0],
        "pc2":       coords[:, 1],
    })

    # sample sample_n conversations per category
    sampled_roots = []
    for cat in cats:
        roots = df[df["category"] == cat]["conv_root"].unique()
        n = min(sample_n, len(roots))
        sampled_roots.extend(np.random.choice(roots, n, replace=False).tolist())

    df = df[df["conv_root"].isin(sampled_roots)].copy()

    # plot and save automatically
    chart = plot_trajectory(df, rep=rep, explained=explained, categories=cats)
    suffix = "sparse" if rep == "sparse" else "dense"
    save_chart(chart, f"trajectory_{suffix}")

    return df





def compute_feature_contrast(activations, classification, turns=[0, 1]):
    """
    compute per-feature f-scores for three category contrasts across all
    turn and rep combinations. plots and saves a 4x3 grid automatically.

    why: identifies which individual features activate differently across
    failure categories. comparing sparse vs dense and t0 vs t1 shows whether
    the sae decomposes hidden states into more category-relevant dimensions.

    args:
        activations: output of load_activations().
        classification: output of classify_predictions().
    returns:
        pd.DataFrame with columns [turn, rep, feature_idx,
        f_pass_vs_interference, f_pass_vs_forgetting, f_interference_vs_forgetting].
    """

    # build reverse map: conv_root -> category
    conv_to_cat = {}
    for constraint, buckets in classification.items():
        for cat, info in buckets.items():
            for root in info["ids"]:
                conv_to_cat[root] = cat

    all_rows = []

    for rep, key in [("sparse", "activation"), ("dense", "hidden")]:
        for turn in turns:
            vectors, categories = [], []
            for conv_id, turn_data in activations.items():
                if turn not in turn_data:
                    continue
                if conv_id not in conv_to_cat:
                    continue
                v = turn_data[turn][key].float().numpy()
                vectors.append(v)
                categories.append(conv_to_cat[conv_id])

            X = np.stack(vectors)
            categories = np.array(categories)

            X_pass  = X[categories == "pass"]
            X_inter = X[categories == "interference"]
            X_forget = X[categories == "forgetting"]

            n_features = X.shape[1]

            for i in range(n_features):
                f_pi, _ = f_oneway(X_pass[:, i], X_inter[:, i])
                f_pf, _ = f_oneway(X_pass[:, i], X_forget[:, i])
                f_if, _ = f_oneway(X_inter[:, i], X_forget[:, i])

                all_rows.append({
                    "turn":                          turn,
                    "rep":                           rep,
                    "feature_idx":                   i,
                    "f_pass_vs_interference":        float(f_pi) if np.isfinite(f_pi) else 0.0,
                    "f_pass_vs_forgetting":          float(f_pf) if np.isfinite(f_pf) else 0.0,
                    "f_interference_vs_forgetting":  float(f_if) if np.isfinite(f_if) else 0.0,
                })

    df = pd.DataFrame(all_rows)

    chart = plot_feature_contrast(df, turns=turns)
    save_chart(chart, "feature_contrast")

    return df
