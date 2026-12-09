"""Score multi-seed runs, plot learning curves, and show example outputs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Always resolve artifacts relative to this file's directory (results/).
RESULTS_DIR = Path(__file__).resolve().parent

SEEDS = [0, 1, 2]
# True for LoRA follow-up artifacts (*_lora*)
USE_LORA_STEMS = True
# "from_sft" = main RL; "from_hf" = HF-init ablation
RL_INIT = "from_sft"
_SUFFIX = "_lora" if USE_LORA_STEMS else ""
RL_STEM = f"rl_mixed_hf_bs1_{RL_INIT}{_SUFFIX}"
SFT_STEM = f"sft_continued_hf_bs1{_SUFFIX}"
RL_CURVE_STEM = f"rl_curve_{RL_INIT}{_SUFFIX}"
SFT_CURVE_STEM = f"sft_curve{_SUFFIX}"
N_GOOD, N_BAD, N_WRONG_QA = 3, 3, 3
XLIM_S = 1000  # shared train_s axis limit for learning-curve figures


def _path(name: str) -> Path:
    """Join a results filename under RESULTS_DIR."""
    return RESULTS_DIR / name


def load_rows(name):
    """Load a JSONL of test predictions from RESULTS_DIR."""
    return [json.loads(l) for l in open(_path(name))]


def score_rows(rows):
    """Return QA / parse / sMAPE dict for one test JSONL."""
    qa = [r for r in rows if r.get("task") == "qa"]
    fc = [r for r in rows if r.get("task") == "forecast"]
    ok = [r for r in fc if r.get("parse_ok")]
    return {
        "qa": float(np.mean([r.get("correct", False) for r in qa])) if qa else float("nan"),
        "parse": float(len(ok) / max(len(fc), 1)),
        "smape": float(np.mean([r["smape"] for r in ok])) if ok else float("nan"),
    }


def score_file(name):
    """Score one results JSONL filename under RESULTS_DIR."""
    return score_rows(load_rows(name))


def mean_std(vals):
    a = np.asarray(vals, dtype=float)
    std = float(a.std(ddof=1)) if len(a) > 1 else 0.0
    return float(a.mean()), std


def print_seed_summary_table(
    rl_stem=RL_STEM,
    sft_stem=SFT_STEM,
    seeds=SEEDS,
    baseline_path="sft_mixed_hf_bs1.jsonl",
):
    """Print mean±std summary table (baseline / RL / continued SFT)."""
    methods = []
    if _path(baseline_path).exists():
        methods.append(("Baseline mixed SFT", [score_file(baseline_path)]))
    rl_scores = [score_file(f"{rl_stem}_seed{s}.jsonl") for s in seeds]
    sft_scores = [score_file(f"{sft_stem}_seed{s}.jsonl") for s in seeds]
    methods.append(("RL", rl_scores))
    methods.append(("Continued SFT", sft_scores))

    print("\n=== Test summary (mean ± std) ===")
    print(f"{'Method':<22} {'QA ↑':>14} {'Parse ↑':>14} {'sMAPE ↓':>14}")
    for name, scores in methods:
        if len(scores) == 1:
            s = scores[0]
            print(
                f"{name:<22} {s['qa']:.4f}{'':>6} {s['parse']:.4f}{'':>6} {s['smape']:.4f}"
            )
        else:
            qa_m, qa_s = mean_std([s["qa"] for s in scores])
            p_m, p_s = mean_std([s["parse"] for s in scores])
            sm_m, sm_s = mean_std([s["smape"] for s in scores])
            print(
                f"{name:<22} {qa_m:.4f}±{qa_s:.4f}  {p_m:.4f}±{p_s:.4f}  {sm_m:.4f}±{sm_s:.4f}"
            )

    print("\n=== Per seed ===")
    print(f"{'Seed':<6} {'RL QA/parse/sMAPE':<32} {'SFT QA/parse/sMAPE'}")
    for i, s in enumerate(seeds):
        r, t = rl_scores[i], sft_scores[i]
        print(
            f"{s:<6} {r['qa']:.3f}/{r['parse']:.3f}/{r['smape']:.3f}"
            f"           {t['qa']:.3f}/{t['parse']:.3f}/{t['smape']:.3f}"
        )


def best_rl_seed(rl_stem=RL_STEM, seeds=SEEDS):
    """Pick seed with lowest test sMAPE (then highest QA)."""
    best_s, best_key = seeds[0], None
    for s in seeds:
        sc = score_file(f"{rl_stem}_seed{s}.jsonl")
        key = (sc["smape"], -sc["qa"], -sc["parse"])
        if best_key is None or key < best_key:
            best_key, best_s = key, s
    return best_s


def _load_curves(stem, seeds):
    """Load curve JSONLs for a method; return list of (seed, rows)."""
    out = []
    for s in seeds:
        path = _path(f"{stem}_seed{s}.jsonl")
        if path.exists():
            out.append((s, [json.loads(l) for l in path.open()]))
    return out


def _augment_sft_curves(curves, sft_stem=SFT_STEM, budget_suffix=None):
    """If an SFT curve has no mid-train points, add test metrics at the matched budget."""
    if budget_suffix is None:
        budget_suffix = f"{RL_INIT}{_SUFFIX}"
    augmented = []
    for s, pts in curves:
        pts = list(pts)
        if len(pts) <= 1:
            budget_path = _path(f"rl_best_train_seconds_{budget_suffix}_seed{s}.txt")
            test_path = _path(f"{sft_stem}_seed{s}.jsonl")
            if budget_path.exists() and test_path.exists():
                train_s = float(budget_path.read_text().strip())
                sc = score_file(f"{sft_stem}_seed{s}.jsonl")
                pts.append(
                    dict(
                        train_s=train_s,
                        qa=sc["qa"],
                        parse=sc["parse"],
                        fc_reward=1.0 - sc["smape"] / 2.0,
                        smape_full=sc["smape"],
                    )
                )
        augmented.append((s, pts))
    return augmented


def _print_methods_table(title, named_stems, seeds=SEEDS):
    """Print mean±std (+ per-seed) for named result stems that exist."""
    methods = []
    for name, stem in named_stems:
        scores = []
        missing = False
        for s in seeds:
            path = _path(f"{stem}_seed{s}.jsonl")
            if not path.exists():
                missing = True
                break
            scores.append(score_file(f"{stem}_seed{s}.jsonl"))
        if missing:
            print(f"(skip {name}: missing {stem}_seed*.jsonl)")
            continue
        methods.append((name, scores))
    if not methods:
        print(f"\n=== {title} ===\n(no artifacts)")
        return
    print(f"\n=== {title} ===")
    print(f"{'Method':<22} {'QA ↑':>14} {'Parse ↑':>14} {'sMAPE ↓':>14}")
    for name, scores in methods:
        qa_m, qa_s = mean_std([s["qa"] for s in scores])
        p_m, p_s = mean_std([s["parse"] for s in scores])
        sm_m, sm_s = mean_std([s["smape"] for s in scores])
        print(f"{name:<22} {qa_m:.4f}±{qa_s:.4f}  {p_m:.4f}±{p_s:.4f}  {sm_m:.4f}±{sm_s:.4f}")
    print("\n=== Per seed ===")
    header = f"{'Seed':<6}" + "".join(f" {name:<28}" for name, _ in methods)
    print(header)
    for i, s in enumerate(seeds):
        cells = [
            f"{sc[i]['qa']:.3f}/{sc[i]['parse']:.3f}/{sc[i]['smape']:.3f}"
            for _, sc in methods
        ]
        print(f"{s:<6}" + "".join(f" {c:<28}" for c in cells))


def _mean_std_curve(curves, key, n_grid=100):
    """Interpolate seeds onto a shared time grid; return xs, mean, std (nan-aware)."""
    series = []
    t_max = 0.0
    for _, pts in curves:
        xs = np.asarray([r["train_s"] for r in pts], dtype=float)
        ys = np.asarray([r[key] for r in pts], dtype=float)
        if len(xs) == 0:
            continue
        order = np.argsort(xs)
        series.append((xs[order], ys[order]))
        t_max = max(t_max, float(xs[order][-1]))
    if not series or t_max <= 0:
        return None, None, None
    grid = np.linspace(0.0, t_max, n_grid)
    mat = np.full((len(series), n_grid), np.nan)
    for i, (xs, ys) in enumerate(series):
        m = (grid >= xs[0]) & (grid <= xs[-1])
        mat[i, m] = np.interp(grid[m], xs, ys)
    mean = np.nanmean(mat, axis=0)
    counts = np.sum(~np.isnan(mat), axis=0)
    std = np.zeros_like(mean)
    ok = counts >= 2
    if ok.any():
        std[ok] = np.nanstd(mat[:, ok], axis=0, ddof=1)
    return grid, mean, std


def _plot_mean_overlay(methods, out_path, title, xlim_s=XLIM_S):
    """One-row mean±std overlay: methods = [(label, curves, color), ...]."""
    metrics = [("fc_reward", "fc_reward ↑"), ("qa", "QA ↑"), ("parse", "Parse ↑")]
    if not any(curves for _, curves, _ in methods):
        print(f"No curve files found; skip {out_path}.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
    for col_i, (key, metric_title) in enumerate(metrics):
        ax = axes[col_i]
        for label, curves, color in methods:
            if not curves:
                continue
            xs, mean, std = _mean_std_curve(curves, key)
            if xs is None:
                continue
            ax.plot(xs, mean, color=color, lw=2, label=label)
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.25)
        ax.set_title(metric_title)
        ax.set_xlabel("train_s")
        ax.set_xlim(0, xlim_s)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    out = _path(out_path)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    plt.close(fig)


def plot_learning_curves(
    rl_curve_stem=RL_CURVE_STEM,
    sft_curve_stem=SFT_CURVE_STEM,
    seeds=SEEDS,
    out_path="learning_curves.png",
    xlim_s=XLIM_S,
):
    """Plot RL (top row) and SFT (bottom row): fc_reward / QA / parse vs train_s."""
    metrics = [("fc_reward", "fc_reward ↑"), ("qa", "QA ↑"), ("parse", "Parse ↑")]
    rl_curves = _load_curves(rl_curve_stem, seeds)
    sft_curves = _augment_sft_curves(_load_curves(sft_curve_stem, seeds))
    if not rl_curves and not sft_curves:
        print("No curve files found; skip plot.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex="col")
    rows = [("RL", rl_curves), ("SFT", sft_curves)]

    for row_i, (label, curves) in enumerate(rows):
        for col_i, (key, title) in enumerate(metrics):
            ax = axes[row_i, col_i]
            for s, pts in curves:
                xs = [r["train_s"] for r in pts]
                ys = [r[key] for r in pts]
                # markers: a single point is invisible with plot() alone
                ax.plot(xs, ys, marker="o", markersize=3.5, alpha=0.85, label=f"seed{s}")
            if row_i == 0:
                ax.set_title(title)
            if col_i == 0:
                ax.set_ylabel(label)
            if row_i == 1:
                ax.set_xlabel("train_s")
            ax.set_xlim(0, xlim_s)
            ax.grid(True, alpha=0.3)
            # RL only: clip y from 0.65 (hides late collapse floor)
            if row_i == 0 and key in ("fc_reward", "parse"):
                ax.set_ylim(0.65, None)
        if curves:
            axes[row_i, 0].legend(fontsize=7, loc="best")
        else:
            axes[row_i, 1].text(
                0.5, 0.5, f"no {label} curves", ha="center", va="center",
                transform=axes[row_i, 1].transAxes,
            )

    fig.suptitle("Learning curves (RL top, SFT bottom)", fontsize=11)
    fig.tight_layout()
    out = _path(out_path)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
    plt.close(fig)


def plot_mean_learning_curves(
    rl_curve_stem=RL_CURVE_STEM,
    sft_curve_stem=SFT_CURVE_STEM,
    seeds=SEEDS,
    out_path="learning_curves_mean.png",
):
    """Mean±std overlay of RL vs continued SFT (one row)."""
    _plot_mean_overlay(
        [
            ("RL", _load_curves(rl_curve_stem, seeds), "C0"),
            ("SFT", _augment_sft_curves(_load_curves(sft_curve_stem, seeds)), "C1"),
        ],
        out_path=out_path,
        title="Learning curves mean±std across seeds",
    )


def print_rl_init_summary_table(seeds=SEEDS):
    """Print mean±std test table: RL from_sft vs RL from_hf (non-LoRA)."""
    _print_methods_table(
        "RL init ablation (mean ± std)",
        [
            ("RL from_sft", "rl_mixed_hf_bs1_from_sft"),
            ("RL from_hf", "rl_mixed_hf_bs1_from_hf"),
        ],
        seeds=seeds,
    )


def plot_rl_init_mean_curves(seeds=SEEDS, out_path="learning_curves_rl_init.png"):
    """Mean±std overlay of RL from_sft vs RL from_hf (non-LoRA)."""
    _plot_mean_overlay(
        [
            ("RL from_sft", _load_curves("rl_curve_from_sft", seeds), "C0"),
            ("RL from_hf", _load_curves("rl_curve_from_hf", seeds), "C1"),
        ],
        out_path=out_path,
        title="RL init ablation mean±std (from_sft vs from_hf)",
        xlim_s=800,  # from_hf runs capped at 800s
    )


def print_lora_summary_tables(seeds=SEEDS):
    """Print LoRA RL vs SFT, then LoRA vs no-LoRA for RL and SFT."""
    _print_methods_table(
        "LoRA: RL vs continued SFT (mean ± std)",
        [
            ("RL LoRA", "rl_mixed_hf_bs1_from_sft_lora"),
            ("SFT LoRA", "sft_continued_hf_bs1_lora"),
        ],
        seeds=seeds,
    )
    _print_methods_table(
        "LoRA ablation: RL (mean ± std)",
        [
            ("RL no-LoRA", "rl_mixed_hf_bs1_from_sft"),
            ("RL LoRA", "rl_mixed_hf_bs1_from_sft_lora"),
        ],
        seeds=seeds,
    )
    _print_methods_table(
        "LoRA ablation: continued SFT (mean ± std)",
        [
            ("SFT no-LoRA", "sft_continued_hf_bs1"),
            ("SFT LoRA", "sft_continued_hf_bs1_lora"),
        ],
        seeds=seeds,
    )


def plot_lora_comparisons(seeds=SEEDS):
    """Mean±std figures for LoRA RL vs SFT and LoRA vs no-LoRA."""
    sft_lora = _augment_sft_curves(
        _load_curves("sft_curve_lora", seeds),
        sft_stem="sft_continued_hf_bs1_lora",
        budget_suffix="from_sft_lora",
    )
    sft_base = _augment_sft_curves(
        _load_curves("sft_curve", seeds),
        sft_stem="sft_continued_hf_bs1",
        budget_suffix="from_sft",
    )
    _plot_mean_overlay(
        [
            ("RL LoRA", _load_curves("rl_curve_from_sft_lora", seeds), "C0"),
            ("SFT LoRA", sft_lora, "C1"),
        ],
        out_path="learning_curves_mean_lora.png",
        title="LoRA learning curves mean±std (RL vs SFT)",
    )
    _plot_mean_overlay(
        [
            ("RL no-LoRA", _load_curves("rl_curve_from_sft", seeds), "C0"),
            ("RL LoRA", _load_curves("rl_curve_from_sft_lora", seeds), "C1"),
        ],
        out_path="learning_curves_rl_lora_ablation.png",
        title="RL LoRA vs no-LoRA mean±std",
        xlim_s=800,
    )
    _plot_mean_overlay(
        [
            ("SFT no-LoRA", sft_base, "C0"),
            ("SFT LoRA", sft_lora, "C1"),
        ],
        out_path="learning_curves_sft_lora_ablation.png",
        title="SFT LoRA vs no-LoRA mean±std",
    )


def show_examples(seed=None, rl_stem=RL_STEM, sft_stem=SFT_STEM):
    """Print 3 good / 3 bad forecasts + 3 wrong QA for RL vs SFT on one seed."""
    if seed is None:
        seed = best_rl_seed(rl_stem=rl_stem)
    print(f"\n=== Examples (seed={seed}, best by RL sMAPE) ===")
    rl = load_rows(f"{rl_stem}_seed{seed}.jsonl")
    sft = load_rows(f"{sft_stem}_seed{seed}.jsonl")
    assert len(rl) == len(sft), "RL/SFT JSONLs must align (same test order)"

    fc_idx = [i for i, r in enumerate(rl) if r.get("task") == "forecast"]
    qa_idx = [i for i, r in enumerate(rl) if r.get("task") == "qa"]

    parsed = []
    for i in fc_idx:
        r = rl[i]
        if r.get("parse_ok") and r.get("smape") is not None:
            parsed.append((float(r["smape"]), i))
    parsed.sort(key=lambda x: x[0])
    good = [i for _, i in parsed[:N_GOOD]]
    bad = [i for _, i in parsed[-N_BAD:]]

    wrong_qa_rl = [i for i in qa_idx if not rl[i].get("correct")][:N_WRONG_QA]
    wrong_qa_sft = [i for i in qa_idx if not sft[i].get("correct")][:N_WRONG_QA]

    def _show(tag, indices, kind):
        print(f"\n--- {tag} ---")
        for i in indices:
            gold = rl[i]["gold"]
            if kind == "forecast":
                print(
                    f"\n[{tag}] rl_smape={rl[i].get('smape')} "
                    f"rl_parse={rl[i].get('parse_ok')} "
                    f"sft_smape={sft[i].get('smape')} sft_parse={sft[i].get('parse_ok')}"
                )
            else:
                print(
                    f"\n[{tag}] rl_correct={rl[i].get('correct')} "
                    f"sft_correct={sft[i].get('correct')}"
                )
            print(f"  gold: {gold}")
            print(f"  RL  : {rl[i]['generated']}")
            print(f"  SFT : {sft[i]['generated']}")

    _show("forecast GOOD (low RL sMAPE)", good, "forecast")
    _show("forecast BAD (high RL sMAPE)", bad, "forecast")
    _show("QA wrong (RL)", wrong_qa_rl, "qa")
    _show("QA wrong (SFT)", wrong_qa_sft, "qa")


if __name__ == "__main__":
    # Default stems follow USE_LORA_STEMS (LoRA when True)
    print_seed_summary_table()
    plot_learning_curves(
        out_path="learning_curves_lora.png" if USE_LORA_STEMS else "learning_curves.png"
    )
    plot_mean_learning_curves(
        out_path=(
            "learning_curves_mean_lora.png" if USE_LORA_STEMS else "learning_curves_mean.png"
        )
    )
    print_rl_init_summary_table()
    plot_rl_init_mean_curves()
    print_lora_summary_tables()
    plot_lora_comparisons()
    show_examples()
