"""Success-rate curves (mean +/- std over seeds) and a final-success summary table.

Usage:
  python scripts/plot_results.py \
    --group reach:reach_sac,reach_sac_her \
    --group push:push_sac,push_sac_her,push_sac_dense,sb3_push \
    --out-dir paper/figures
"""
import argparse
import csv
import glob
import os

import matplotlib.pyplot as plt
import numpy as np


def load_run(run_dir: str, metric: str = "eval_success"):
    csv_path = os.path.join(run_dir, "progress.csv")
    if not os.path.exists(csv_path):
        return None
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    if not rows or metric not in rows[0]:
        return None
    steps = np.array([float(r["env_steps"]) for r in rows])
    value = np.array([float(r[metric]) for r in rows])
    return steps, value


def load_exp(runs_root: str, exp_name: str, metric: str = "eval_success"):
    """Returns (steps, value_matrix) where value_matrix is (n_seeds, n_points),
    interpolated onto the shortest seed's step grid so seeds can be averaged."""
    seed_dirs = sorted(glob.glob(os.path.join(runs_root, exp_name, "seed*")))
    curves = []
    for d in seed_dirs:
        r = load_run(d, metric)
        if r is not None:
            curves.append(r)
    if not curves:
        print(f"WARNING: no completed runs found for '{exp_name}' under {runs_root}")
        return None, None
    ref_steps = min(curves, key=lambda c: len(c[0]))[0]
    aligned = [np.interp(ref_steps, steps, value) for steps, value in curves]
    return ref_steps, np.stack(aligned)


LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1))]


def plot_group(runs_root: str, group_name: str, exp_names: list, out_dir: str,
                metric: str = "eval_success", ylabel: str = None, log_y: bool = False):
    plt.figure(figsize=(6, 4))
    summary_rows = []
    for i, exp in enumerate(exp_names):
        steps, mat = load_exp(runs_root, exp, metric)
        if steps is None:
            continue
        mean, std = mat.mean(axis=0), mat.std(axis=0)
        # distinct linestyles so curves that overlap exactly (e.g. two methods both
        # pinned at 1.0) don't silently hide one another behind the other's line
        plt.plot(steps, mean, label=exp, linestyle=LINESTYLES[i % len(LINESTYLES)])
        plt.fill_between(steps, mean - std, mean + std, alpha=0.15)
        summary_rows.append((exp, mat.shape[0], mean[-1], std[-1]))

    plt.xlabel("Environment steps")
    plt.ylabel(ylabel or metric)
    plt.title(group_name)
    if metric == "eval_success":
        plt.ylim(-0.05, 1.05)
    if log_y:
        plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{group_name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved {out_path}")

    print(f"\n{group_name} final {metric} (mean +/- std over seeds):")
    for exp, n_seeds, mean, std in summary_rows:
        print(f"  {exp:25s} n={n_seeds}  {mean:.3f} +/- {std:.3f}")
    return summary_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", default="runs")
    p.add_argument("--out-dir", default="paper/figures")
    p.add_argument("--group", action="append", required=True,
                   help="name:exp1,exp2,... (repeatable)")
    p.add_argument("--metric", default="eval_success")
    p.add_argument("--ylabel", default=None)
    p.add_argument("--log-y", action="store_true")
    args = p.parse_args()

    for group_spec in args.group:
        name, exps = group_spec.split(":")
        exp_names = exps.split(",")
        plot_group(args.runs_root, name, exp_names, args.out_dir, args.metric, args.ylabel, args.log_y)


if __name__ == "__main__":
    main()
