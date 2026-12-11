#!/usr/bin/env python
"""Step 8 - Aggregate every IFEval result into the tables and figures of the report.

Safe to run at any time (partial results are fine). Produces, under <results_dir>:
  tables/all_runs.csv                      one row per evaluated run (+ baselines)
  tables/main_matrix_<metric>.csv          4 targets x {base, human, syn-*}
  tables/main_matrix_delta_vs_human_<metric>.csv
  tables/key_conditions_seed_summary.csv   mean / std over seeds for the key conditions
  tables/contamination_ablation.csv        original vs. cleaned data
  tables/mixture_ablation.csv              0/25/50/75/100 % synthetic, mean / std
  tables/compute_summary.csv               training time per run
  figures/*.png
  summary.md                               human-readable summary incl. the two hypothesis tests
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from synthhuman.config import load_config  # noqa: E402
from synthhuman.io_utils import get_logger, read_json, read_jsonl  # noqa: E402

log = get_logger("08_aggregate")
METRICS = ["prompt_strict", "inst_strict", "prompt_loose", "inst_loose"]
PRIMARY = "prompt_strict"

# Validated categorical palette (fixed slot order) + sequential / diverging ramps
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
DIV_BLUE, DIV_MID, DIV_RED = "#2a78d6", "#f0efec", "#e34948"
TEXT, TEXT2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def data_origin(data_key: str) -> str:
    if data_key == "base":
        return "base"
    if data_key.startswith("mix-"):
        return "mixture"
    if data_key.endswith("-clean"):
        return "clean"
    return "human" if data_key == "human" else "synthetic"


def generator_of(data_key: str):
    k = data_key[:-6] if data_key.endswith("-clean") else data_key
    return k[4:] if k.startswith("syn-") else None


def relation(cfg, target, data_key):
    g = generator_of(data_key)
    if g is None:
        return data_origin(data_key)
    if g == target:
        return "self"
    return "same_family" if cfg.same_family(g, target) else "cross_family"


def load_runs(cfg):
    manifest = {r["run_id"]: r for r in read_jsonl(cfg.manifest_path)} if cfg.manifest_path.exists() else {}
    rows = []
    for p in sorted(cfg.eval_dir.glob("*.json")):
        try:
            res = read_json(p)
        except Exception as e:  # pragma: no cover
            log.warning(f"could not read {p}: {e}")
            continue
        rid = res["run_id"]
        m = manifest.get(rid, {})
        if rid.endswith("__base"):
            target = rid[: -len("__base")]
            data_key, seed, group = "base", None, "base"
        else:
            parts = rid.split("__")
            target, data_key = parts[0], parts[1]
            seed = int(parts[2][1:]) if len(parts) > 2 else None
            group = m.get("group", "unknown")
        row = {"run_id": rid, "group": group, "target": target, "target_hf": m.get("target_hf", res.get("model")),
               "family": cfg.models[target].family if target in cfg.models else None,
               "data_key": data_key, "data_origin": data_origin(data_key), "generator": generator_of(data_key),
               "relation": relation(cfg, target, data_key) if target in cfg.models else None,
               "seed": seed, "n_prompts": res.get("n_prompts"), "reuse_from": m.get("reuse_from", "")}
        row.update({k: res["metrics"].get(k) for k in METRICS})
        row.update({f"{k}_trial_std": res.get("metrics_std", {}).get(k) for k in METRICS})
        squad_p = cfg.squad_dir / f"{rid}.json"
        if squad_p.exists():
            squad = read_json(squad_p)
            row.update({"squad_exact_match": squad.get("metrics", {}).get("exact_match"),
                        "squad_f1": squad.get("metrics", {}).get("f1"),
                        "squad_exact_match_trial_std": squad.get("metrics_std", {}).get("exact_match"),
                        "squad_f1_trial_std": squad.get("metrics_std", {}).get("f1"),
                        "squad_n_examples": squad.get("n_examples")})
        row["n_empty_responses"] = res["metrics"].get("n_empty_responses")
        ts = cfg.runs_dir / rid / "train_summary.json"
        if ts.exists():
            t = read_json(ts)
            row.update({"train_loss": t.get("train_loss"), "global_steps": t.get("global_steps"),
                        "train_runtime_s": t.get("train_runtime_s"), "sec_per_step": t.get("sec_per_step"),
                        "n_train_examples": t.get("n_examples"), "gpu_name": t.get("gpu_name"),
                        "world_size": t.get("world_size")})
        rows.append(row)
    # runs that reuse another run's result (contamination ablation with identical data)
    for rid, m in manifest.items():
        if m.get("reuse_from") and not any(r["run_id"] == rid for r in rows):
            src = next((r for r in rows if r["run_id"] == m["reuse_from"]), None)
            if src:
                r = dict(src)
                r.update({"run_id": rid, "group": m["group"], "data_key": m["data_key"], "data_origin": "clean",
                          "reuse_from": m["reuse_from"]})
                rows.append(r)
    df = pd.DataFrame(rows)
    return df, manifest


def pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100*x:.1f}"


def fmt_ms(mean, std, n=None):
    """'37.5 ± 1.2' or just '37.5' when there is a single seed / no std."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "n/a"
    if std is None or (isinstance(std, float) and math.isnan(std)) or (n is not None and n < 2):
        return f"{100*mean:.1f}"
    return f"{100*mean:.1f} ± {100*std:.1f}"


def build_main_matrix(cfg, df, metric):
    targets = sorted(cfg.targets, key=lambda t: cfg.models[t].size_b)
    cols = ["base", "human"] + [f"syn-{g}" for g in cfg.generators]
    mat = pd.DataFrame(index=targets, columns=cols, dtype=float)
    sub = df[(df.group.isin(["main", "base"])) & ((df.seed == cfg.seed) | df.seed.isna())]
    for _, r in sub.iterrows():
        if r.data_key in cols and r.target in targets:
            mat.loc[r.target, r.data_key] = r[metric]
    delta = mat[[c for c in cols if c != "human"]].sub(mat["human"], axis=0)
    return mat, delta


def seed_summary(df, groups=("main", "seeds")):
    sub = df[df.group.isin(groups) & df.data_origin.isin(["human", "synthetic"])]
    if sub.empty:
        return pd.DataFrame()
    agg = sub.groupby(["target", "data_key", "relation"]).agg(
        n_seeds=("seed", "nunique"), **{f"{m}_mean": (m, "mean") for m in METRICS},
        **{f"{m}_std": (m, "std") for m in METRICS}).reset_index()
    return agg.sort_values(["target", "data_key"])


def contamination_table(cfg, df):
    rep_p = cfg.results_dir / "contamination" / "report.json"
    rep = read_json(rep_p)["datasets"] if rep_p.exists() else {}
    rows = []
    for _, r in df[df.group == "contam"].iterrows():
        orig_key = r.data_key[: -len("-clean")]
        orig = df[(df.target == r.target) & (df.data_key == orig_key) & (df.seed == r.seed) & (df.group == "main")]
        o = orig.iloc[0] if len(orig) else None
        row = {"target": r.target, "data_key": orig_key, "n_flagged": rep.get(orig_key, {}).get("n_flagged"),
               "frac_flagged": rep.get(orig_key, {}).get("frac_flagged"),
               "reused_original_run": bool(r.reuse_from)}
        for m in METRICS:
            row[f"{m}_original"] = o[m] if o is not None else None
            row[f"{m}_clean"] = r[m]
            row[f"{m}_delta"] = (r[m] - o[m]) if o is not None else None
        rows.append(row)
    return pd.DataFrame(rows)


def mixture_table(cfg, df):
    mx = cfg.experiments.get("mixtures") or {}
    rows = []
    for t in mx.get("targets", []):
        pts = {0: df[(df.target == t) & (df.data_key == "human") & df.group.isin(["main", "seeds"])],
               100: df[(df.target == t) & (df.data_key == f"syn-{t}") & df.group.isin(["main", "seeds"])]}
        for f in mx.get("synthetic_fracs", []):
            p = int(round(100 * float(f)))
            pts[p] = df[(df.target == t) & (df.data_key == f"mix-{t}-{p}")]
        for p, sub in sorted(pts.items()):
            if sub.empty:
                continue
            row = {"target": t, "pct_synthetic": p, "n_seeds": sub.seed.nunique()}
            for m in METRICS:
                row[f"{m}_mean"] = sub[m].mean()
                row[f"{m}_std"] = sub[m].std() if len(sub) > 1 else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def hypothesis_tests(cfg, mat: pd.DataFrame, metric: str):
    """The two pre-registered decision rules of the proposal (Sec. 5)."""
    out = {"metric": metric}
    syn_cols = [c for c in mat.columns if c.startswith("syn-")]
    # H1: synthetic ~ human. NOT supported if ALL targets are worse with EVERY synthetic set.
    all_worse = []
    for t in mat.index:
        h = mat.loc[t, "human"]
        vals = mat.loc[t, syn_cols].dropna()
        all_worse.append(bool(len(vals) and pd.notna(h) and (vals < h).all()))
    n_eval = sum(1 for t in mat.index if pd.notna(mat.loc[t, "human"]) and mat.loc[t, syn_cols].notna().any())
    out["H1_targets_evaluated"] = n_eval
    out["H1_targets_worse_with_every_synthetic_set"] = int(sum(all_worse))
    out["H1_not_supported"] = bool(n_eval > 0 and sum(all_worse) == n_eval)
    # H2: same-family better. NOT supported if cross-family >= same-family for >= 3 of 4 targets.
    n_cross_ge = 0
    details = {}
    for t in mat.index:
        same = [c for c in syn_cols if cfg.same_family(c[4:], t)]
        cross = [c for c in syn_cols if not cfg.same_family(c[4:], t)]
        s = mat.loc[t, same].dropna()
        c = mat.loc[t, cross].dropna()
        if len(s) and len(c):
            details[t] = {"same_family_mean": float(s.mean()), "cross_family_mean": float(c.mean()),
                          "best_same": float(s.max()), "best_cross": float(c.max())}
            if c.mean() >= s.mean():
                n_cross_ge += 1
    out["H2_targets_evaluated"] = len(details)
    out["H2_targets_where_cross_family_>=_same_family"] = n_cross_ge
    out["H2_not_supported"] = bool(len(details) and n_cross_ge >= min(3, len(details)))
    out["H2_details"] = details
    return out


# ----------------------------------------------------------------------------- figures
def make_figures(cfg, df, mats, deltas, mix, seeds_df, fig_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
    fig_dir.mkdir(parents=True, exist_ok=True)
    mat = mats[PRIMARY]
    delta = deltas[PRIMARY]
    gens = [f"syn-{g}" for g in cfg.generators]
    targets = list(mat.index)

    # --- Fig 1: generator x target heatmaps (absolute + delta vs human)
    if mat[gens].notna().any().any():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        seq = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
        div = LinearSegmentedColormap.from_list("div", [DIV_BLUE, DIV_MID, DIV_RED][::-1])
        m = mat[gens].astype(float).values * 100
        ax = axes[0]
        im = ax.imshow(m, cmap=seq, aspect="auto", vmin=_nanmin(m), vmax=_nanmax(m))
        _annotate(ax, m, fmt="{:.1f}", light_thr=(_nanmin(m) + _nanmax(m)) / 2)
        ax.set_xticks(range(len(gens))); ax.set_xticklabels([g[4:] for g in gens], rotation=0)
        ax.set_yticks(range(len(targets))); ax.set_yticklabels(targets)
        ax.set_xlabel("generator of the synthetic data"); ax.set_ylabel("fine-tuned target")
        ax.set_title("IFEval prompt-level strict acc. (%)", loc="left")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        d = delta[gens].astype(float).values * 100
        ax = axes[1]
        lim = max(1.0, _nanmax(abs(d)))
        im = ax.imshow(d, cmap=div, aspect="auto", norm=TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim))
        _annotate(ax, d, fmt="{:+.1f}", light_thr=None)
        ax.set_xticks(range(len(gens))); ax.set_xticklabels([g[4:] for g in gens])
        ax.set_yticks(range(len(targets))); ax.set_yticklabels(targets)
        ax.set_xlabel("generator of the synthetic data")
        ax.set_title("Δ vs. size-matched human data (pp)", loc="left")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        for ax in axes:
            for t_i, t in enumerate(targets):
                for g_i, g in enumerate(gens):
                    if cfg.same_family(g[4:], t):
                        ax.add_patch(plt.Rectangle((g_i - 0.5, t_i - 0.5), 1, 1, fill=False, lw=1.6,
                                                   ec=TEXT, ls="--" if g[4:] != t else "-"))
        fig.text(0.01, 0.01, "outlined cells = same family (solid: generator == target)", color=TEXT2, fontsize=8)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(fig_dir / "fig1_generator_target_matrix.png"); plt.close(fig)

    # --- Fig 2: grouped bars per target: base, human, synthetic sets (mean ± std over seeds when available)
    conds = ["base", "human"] + gens
    if mat.notna().any().any():
        fig, ax = plt.subplots(figsize=(max(7, 2.2 * len(targets) + 2), 4))
        w = 0.8 / len(conds)
        for ci, c in enumerate(conds):
            xs, ys, es = [], [], []
            for ti, t in enumerate(targets):
                if c == "base":
                    v, e = mat.loc[t, "base"], 0.0
                else:
                    s = seeds_df[(seeds_df.target == t) & (seeds_df.data_key == c)] if len(seeds_df) else pd.DataFrame()
                    if len(s):
                        v, e = s[f"{PRIMARY}_mean"].iloc[0], (s[f"{PRIMARY}_std"].iloc[0] or 0.0)
                    else:
                        v, e = mat.loc[t, c], 0.0
                if pd.notna(v):
                    xs.append(ti + (ci - len(conds) / 2 + 0.5) * w); ys.append(100 * v); es.append(100 * (e if pd.notna(e) else 0))
            color = "#9a9890" if c == "base" else (TEXT if c == "human" else PALETTE[gens.index(c) % len(PALETTE)])
            ax.bar(xs, ys, width=w * 0.92, color=color, label=c, yerr=es if any(es) else None,
                   error_kw={"elinewidth": 1, "ecolor": TEXT2, "capsize": 2})
        ax.set_xticks(range(len(targets))); ax.set_xticklabels(targets)
        ax.set_ylabel("IFEval prompt-level strict acc. (%)")
        ax.set_title("Original vs. human-tuned vs. synthetic-tuned (±1 std over seeds)", loc="left", fontsize=10)
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(ncol=min(6, len(conds)), fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout(); fig.savefig(fig_dir / "fig2_bars_by_target.png"); plt.close(fig)

    # --- Fig 3: mixture curves
    if len(mix):
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for i, t in enumerate(sorted(mix.target.unique())):
            s = mix[mix.target == t].sort_values("pct_synthetic")
            ax.errorbar(s.pct_synthetic, 100 * s[f"{PRIMARY}_mean"], yerr=100 * s[f"{PRIMARY}_std"].fillna(0),
                        marker="o", ms=5, lw=2, capsize=3, color=PALETTE[i % len(PALETTE)], label=t)
        ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("% of the 2,000 examples that are the target's own synthetic data")
        ax.set_ylabel("IFEval prompt-level strict acc. (%)")
        ax.set_title("Human-synthetic mixtures (mean ± std over seeds)", loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(fig_dir / "fig3_mixture_curves.png"); plt.close(fig)

    # --- Fig 4: strict vs loose, prompt vs instruction level for the main matrix (small multiples)
    main = df[df.group.isin(["main", "base"])]
    if len(main):
        fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=False)
        for ax, metric in zip(axes, METRICS):
            for ci, c in enumerate(conds):
                s = main[main.data_key == c].set_index("target").reindex(targets)[metric]
                color = "#9a9890" if c == "base" else (TEXT if c == "human" else PALETTE[gens.index(c) % len(PALETTE)])
                ax.plot(range(len(targets)), 100 * s.values, marker="o", ms=4, lw=1.5, color=color, label=c)
            ax.set_xticks(range(len(targets))); ax.set_xticklabels(targets, rotation=20, fontsize=8)
            ax.set_title(metric.replace("_", " "), loc="left", fontsize=10)
            ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        axes[0].set_ylabel("accuracy (%)")
        axes[-1].legend(fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(fig_dir / "fig4_all_metrics.png"); plt.close(fig)


def _nanmin(a):
    import numpy as np
    return float(np.nanmin(a)) if np.isfinite(a).any() else 0.0


def _nanmax(a):
    import numpy as np
    return float(np.nanmax(a)) if np.isfinite(a).any() else 1.0


def _annotate(ax, m, fmt, light_thr):
    import numpy as np
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            if np.isnan(v):
                ax.text(j, i, "–", ha="center", va="center", color=TEXT2)
                continue
            color = "white" if (light_thr is not None and v > light_thr) else TEXT
            ax.text(j, i, fmt.format(v), ha="center", va="center", color=color, fontsize=9)


# ----------------------------------------------------------------------------- summary
def write_summary(cfg, df, mats, deltas, seeds_df, contam, mix, hyps, path: Path):
    L = [f"# Results summary - `{cfg.name}`", ""]
    L.append(f"Evaluated runs: **{len(df)}** (groups: {df.group.value_counts().to_dict()})")
    L.append("")
    L.append("## 1. Generator x target matrix (seed %d), IFEval prompt-level strict accuracy (%%)" % cfg.seed)
    L.append("")
    L.append((100 * mats[PRIMARY]).round(1).to_markdown())
    L.append("")
    L.append("Δ vs. human (percentage points):")
    L.append("")
    L.append((100 * deltas[PRIMARY]).round(1).to_markdown())
    L.append("")
    L.append("Instruction-level strict accuracy (%):")
    L.append("")
    L.append((100 * mats["inst_strict"]).round(1).to_markdown())
    L.append("")
    squad_cols = ["run_id", "target", "data_key", "squad_exact_match", "squad_exact_match_trial_std",
                  "squad_f1", "squad_f1_trial_std", "squad_n_examples"]
    if "squad_f1" in df.columns and df.squad_f1.notna().any():
        L.append("## 2. SQuAD v2 answerable validation subset (%, Exact Match / token F1)")
        L.append("")
        sq = df[df.squad_f1.notna()][squad_cols].copy()
        for col in ["squad_exact_match", "squad_exact_match_trial_std", "squad_f1", "squad_f1_trial_std"]:
            sq[col] = (100 * sq[col]).round(1)
        L.append(sq.to_markdown(index=False))
        L.append("")
    L.append("## 3. Pre-registered hypothesis checks (Sec. 5 of the proposal)")
    L.append("")
    for h in hyps:
        L.append(f"**Metric: {h['metric']}**")
        L.append(f"- H1 *synthetic ≈ human*: {h['H1_targets_worse_with_every_synthetic_set']} of "
                 f"{h['H1_targets_evaluated']} targets are worse with **every** synthetic set -> "
                 f"{'**NOT supported**' if h['H1_not_supported'] else 'not rejected'}")
        L.append(f"- H2 *same family is better*: cross-family ≥ same-family for "
                 f"{h['H2_targets_where_cross_family_>=_same_family']} of {h['H2_targets_evaluated']} targets -> "
                 f"{'**NOT supported**' if h['H2_not_supported'] else 'not rejected'}")
        for t, d in h["H2_details"].items():
            L.append(f"    - {t}: same-family mean {100*d['same_family_mean']:.1f} vs cross-family mean "
                     f"{100*d['cross_family_mean']:.1f}")
        L.append("")
    if len(seeds_df):
        L.append("## 4. Key conditions over seeds (mean ± std, prompt-level strict, %)")
        L.append("")
        s = seeds_df.copy()
        s["prompt_strict"] = s.apply(lambda r: fmt_ms(r["prompt_strict_mean"], r["prompt_strict_std"], r["n_seeds"]), axis=1)
        s["inst_strict"] = s.apply(lambda r: fmt_ms(r["inst_strict_mean"], r["inst_strict_std"], r["n_seeds"]), axis=1)
        L.append(s[["target", "data_key", "relation", "n_seeds", "prompt_strict", "inst_strict"]].to_markdown(index=False))
        L.append("")
    if len(contam):
        L.append("## 5. Ablation 1 - contamination check")
        L.append("")
        c = contam.copy()
        for col in ["prompt_strict_original", "prompt_strict_clean", "prompt_strict_delta"]:
            c[col] = (100 * c[col]).round(1)
        L.append(c[["target", "data_key", "n_flagged", "frac_flagged", "reused_original_run",
                    "prompt_strict_original", "prompt_strict_clean", "prompt_strict_delta"]].to_markdown(index=False))
        L.append("")
    if len(mix):
        L.append("## 6. Ablation 2 - human/synthetic mixtures (prompt-level strict, %)")
        L.append("")
        m = mix.copy()
        m["prompt_strict"] = m.apply(lambda r: fmt_ms(r["prompt_strict_mean"], r["prompt_strict_std"], r["n_seeds"]), axis=1)
        L.append(m.pivot(index="target", columns="pct_synthetic", values="prompt_strict").to_markdown())
        L.append("")
    if "train_runtime_s" in df.columns and df.train_runtime_s.notna().any():
        tot_h = df.drop_duplicates("run_id").train_runtime_s.sum() / 3600
        gpu_h = (df.drop_duplicates("run_id").train_runtime_s * df.drop_duplicates("run_id").world_size.fillna(1)).sum() / 3600
        L.append(f"## 7. Compute\n\nTotal training wall-clock: **{tot_h:.1f} h** (≈ {gpu_h:.1f} GPU-hours) over "
                 f"{df.train_runtime_s.notna().sum()} trained runs.")
        L.append("")
    L.append("Figures: `figures/fig1_generator_target_matrix.png`, `figures/fig2_bars_by_target.png`, "
             "`figures/fig3_mixture_curves.png`, `figures/fig4_all_metrics.png`")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    tables = cfg.results_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    df, manifest = load_runs(cfg)
    if df.empty:
        log.warning("no evaluation results found yet")
        return
    df.to_csv(tables / "all_runs.csv", index=False)
    if "squad_f1" in df.columns:
        df[df.squad_f1.notna()][["run_id", "group", "target", "data_key", "seed", "squad_exact_match", "squad_exact_match_trial_std", "squad_f1", "squad_f1_trial_std", "squad_n_examples"]].to_csv(
            tables / "squad_v2_results.csv", index=False)
    mats, deltas = {}, {}
    for m in METRICS:
        mats[m], deltas[m] = build_main_matrix(cfg, df, m)
        mats[m].to_csv(tables / f"main_matrix_{m}.csv")
        deltas[m].to_csv(tables / f"main_matrix_delta_vs_human_{m}.csv")
    seeds_df = seed_summary(df)
    if len(seeds_df):
        seeds_df.to_csv(tables / "key_conditions_seed_summary.csv", index=False)
    contam = contamination_table(cfg, df)
    if len(contam):
        contam.to_csv(tables / "contamination_ablation.csv", index=False)
    mix = mixture_table(cfg, df)
    if len(mix):
        mix.to_csv(tables / "mixture_ablation.csv", index=False)
    if "train_runtime_s" in df.columns:
        df[["run_id", "group", "target", "data_key", "seed", "global_steps", "train_runtime_s", "sec_per_step",
            "world_size", "gpu_name"]].to_csv(tables / "compute_summary.csv", index=False)
    hyps = [hypothesis_tests(cfg, mats[m], m) for m in ("prompt_strict", "inst_strict")]
    (tables / "hypothesis_tests.json").write_text(json.dumps(hyps, indent=2))
    if not args.no_figures:
        try:
            make_figures(cfg, df, mats, deltas, mix, seeds_df, cfg.results_dir / "figures")
        except Exception as e:  # figures must never block the tables
            log.warning(f"figure generation failed: {e!r}")
    write_summary(cfg, df, mats, deltas, seeds_df, contam, mix, hyps, cfg.results_dir / "summary.md")
    log.info(f"{len(df)} runs aggregated -> {tables}  |  summary: {cfg.results_dir / 'summary.md'}")
    print()
    print((100 * mats[PRIMARY]).round(1).to_string())


if __name__ == "__main__":
    main()
