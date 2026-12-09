# SPDX-FileCopyrightText: 2025 Stanford University, ETH Zurich, and the project authors (see CONTRIBUTORS.md)
# SPDX-FileCopyrightText: 2025 This source file is part of the OpenTSLM open-source project.
#
# SPDX-License-Identifier: MIT

##### Copied from test/test_train_EmbedHealthSP.py

import json
import os
import random
import time
from typing import List, Optional

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm
from forecasting_dataset import HORIZON, ForecastingDataset
from opentslm.model.llm.OpenTSLM import OpenTSLM
from opentslm.model_config import (
    GRAD_CLIP_NORM,
    LR_ENCODER,
    LR_PROJECTOR,
    PATCH_SIZE,
    WEIGHT_DECAY,
)
from opentslm.time_series_datasets.TSQADataset import TSQADataset
from opentslm.time_series_datasets.util import (
    extend_time_series_to_match_patch_size_and_aggregate,
)


# Non-LoRA continued SFT from mixed-SFT baseline (encoder/projector only)
USE_LORA = False
_SUFFIX = "_lora" if USE_LORA else ""

SEEDS = [0, 1, 2]
RESULTS_STEM = f"results/sft_continued_hf_bs1{_SUFFIX}"
CKPT_STEM = f"checkpoints/ckpt_sft_continued_hf_bs1{_SUFFIX}"
CURVE_STEM = f"results/sft_curve{_SUFFIX}"
# Match RL-from-SFT budgets when MATCH_RL_BUDGET=True (run rl_ft.py first per seed)
BEST_BUDGET_STEM = f"results/rl_best_train_seconds_from_sft{_SUFFIX}"
# Full wall-clock re-run: ignore RL best-ckpt floor
MATCH_RL_BUDGET = False
TIME_LIMIT_S = 1000
EVAL_EVERY_S = 180  # mid-train quick_eval cadence (match RL)
BATCH_SIZE = 1
MAX_TSQA = 300
MAX_FORECAST = 300

# Non-LoRA mixed SFT baseline; LoRA adapters start fresh
LOAD_FROM_CKPT = "checkpoints/ckpt_sft_mixed_hf_bs1.pt"

# Per-seed paths (set in train)
RESULTS_FILE = f"{RESULTS_STEM}_seed0.jsonl"
CKPT_PATH = f"{CKPT_STEM}_seed0.pt"
BEST_BUDGET_FILE = f"{BEST_BUDGET_STEM}_seed0.txt"



# ---------------------------
# Device setup
# ---------------------------
if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

print(f"Using device: {device}")
# ---------------------------
# Model
# ---------------------------
REPO_ID = "OpenTSLM/llama-3.2-1b-tsqa-sp"


model = OpenTSLM.load_pretrained(
    REPO_ID,
    enable_lora=USE_LORA,
    device=device,
)
print(f"SFT LoRA={USE_LORA} | stems suffix={_SUFFIX!r}")



# Freeze base LLM only when LoRA is off. With LoRA, adapters must stay trainable.
if not USE_LORA:
    for p in model.llm.parameters():
        p.requires_grad = False


param_groups = [
    {
        "params": list(model.encoder.parameters()),
        "lr": LR_ENCODER,
        "weight_decay": WEIGHT_DECAY,
    },
    {
        "params": list(model.projector.projector.parameters()),
        "lr": LR_PROJECTOR,
        "weight_decay": WEIGHT_DECAY,
    },
]
if USE_LORA:
    param_groups.append(
        {
            "params": model.get_lora_parameters(),
            "lr": LR_PROJECTOR,
            "weight_decay": WEIGHT_DECAY,
        }
    )

optimizer = AdamW(param_groups)


# ---------------------------
# Data loaders
# ---------------------------

def take_subset(ds, n):
    if n is None or n >= len(ds):
        return ds
    return Subset(ds, range(n))

def set_seed(seed: int):
    """Seed Python, NumPy, and Torch RNGs for a reproducible run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def merge_data_loaders(
    datasets: List[Dataset],
    shuffle: bool,
    batch_size: int,
    patch_size: int,
    generator: Optional[torch.Generator] = None,
) -> DataLoader:
    """PyTorch DataLoader: an iterator that yields batches.
    ConcatDataset([TSQA subset, Forecast subset])
    length ≈ MAX_TSQA + MAX_FORECAST  
     """
    #one big dataset made of TSQA then forecast.
    merged_ds = ConcatDataset(datasets) # puts the dataset one after another 
    # returns batches from that dataset, shuffled, with padding applied
    return DataLoader(
        merged_ds,
        shuffle=shuffle, # Get interleaved samples from both datasets
        batch_size=batch_size, #fetch batch_size samples from the merged dataset
        generator=generator,
        #pad the batch to the same length (zeros appended to the end)
        collate_fn=lambda batch: extend_time_series_to_match_patch_size_and_aggregate(
            batch, patch_size=patch_size
        ),
    )


def summarize_results_files(paths: List[str]):
    """Print mean±std of QA / parse / sMAPE over seed result JSONLs."""
    qas, parses, smapes = [], [], []
    for p in paths:
        rows = [json.loads(l) for l in open(p)]
        qa = [r for r in rows if r.get("task") == "qa"]
        fc = [r for r in rows if r.get("task") == "forecast"]
        qas.append(sum(r.get("correct", False) for r in qa) / max(len(qa), 1))
        ok = [r for r in fc if r.get("parse_ok")]
        parses.append(len(ok) / max(len(fc), 1))
        smapes.append(
            float(np.mean([r["smape"] for r in ok])) if ok else float("nan")
        )
    def _fmt(xs):
        a = np.asarray(xs, dtype=float)
        return f"{a.mean():.4f} ± {a.std(ddof=1) if len(a) > 1 else 0.0:.4f}"
    print(
        f"\n=== {len(paths)}-seed summary ===\n"
        f"QA: {_fmt(qas)}\nParse: {_fmt(parses)}\nsMAPE: {_fmt(smapes)}"
    )


def _split_datasets(split: str):
    """Build mixed TSQA + forecast dataset list for one split."""
    eos = model.get_eos_token()
    return [
        take_subset(TSQADataset(split, EOS_TOKEN=eos), MAX_TSQA),
        take_subset(ForecastingDataset(split, EOS_TOKEN=eos), MAX_FORECAST),
    ]


train_loader = merge_data_loaders(
    _split_datasets("train"),
    shuffle=True,
    batch_size=BATCH_SIZE,
    patch_size=PATCH_SIZE,
)
val_loader = merge_data_loaders(
    _split_datasets("validation"),
    shuffle=False,
    batch_size=1,
    patch_size=PATCH_SIZE,
)
test_loader = merge_data_loaders(
    _split_datasets("test"),
    shuffle=False,
    batch_size=1,
    patch_size=PATCH_SIZE,
)

# Constant LR (no scheduler) — matches RL short time-budget runs.


# ---------------------------
# Helpers
# ---------------------------
def _parse_forecast(text: str) -> List[float]:
    """Parse space-separated floats from model output; skip non-numeric tokens."""
    values = []
    for tok in text.split():
        try:
            values.append(float(tok))
        except ValueError:
            continue
    return values


def _smape(pred, true) -> float:
    """Symmetric MAPE in [0, 2]; lower is better."""
    pred_a = np.asarray(pred, dtype=float)
    true_a = np.asarray(true, dtype=float)
    return float(
        np.mean(2 * np.abs(pred_a - true_a) / (np.abs(pred_a) + np.abs(true_a) + 1e-8))
    )


def _qa_match(pred: str, gold: str) -> bool:
    """True if pred matches gold; empty pred never counts ('' startswith-tricks gold)."""
    pred_clean = pred.strip()
    gold_clean = gold.strip()
    # empty pred never counts ('' startswith-tricks gold). : before empty generations were counted as correct.
    if not pred_clean:
        return False
    return gold_clean.startswith(pred_clean) or pred_clean == gold_clean


def _save_ckpt(epoch: int, step: int):
    ckpt = {
        "encoder_state": model.encoder.state_dict(),
        "projector_state": model.projector.state_dict(),
        "epoch": int(epoch),
        "step": int(step),
    }
    model.save_lora_state_to_checkpoint(ckpt)
    torch.save(ckpt, CKPT_PATH)


def quick_eval(m, val_batches):
    """Greedy eval on a FIXED val subset. val_batches = list of 1-sample batches."""
    m.eval()
    qa_ok = qa_n = fc_n = fc_parse = 0
    smape_sum = 0.0
    with torch.no_grad():
        for b in val_batches:
            s = b[0]
            # Generate in a greedy mode for deterministic evaluation results.
            g = m.generate(b, do_sample=False, max_new_tokens=50)[0]
            if s.get("task") == "forecast":
                fc_n += 1
                pred = _parse_forecast(g)
                true = s["future"]
                true = true.tolist() if isinstance(true, torch.Tensor) else true
                if len(pred) == HORIZON:
                    fc_parse += 1
                    smape_sum += _smape(pred, true)
                else:
                    smape_sum += 2.0                 # parse failure = worst score
            else:
                qa_n += 1
                qa_ok += int(_qa_match(g, s["answer"]))
    smape_full = smape_sum / max(fc_n, 1)
    return dict(qa=qa_ok / max(qa_n, 1), parse=fc_parse / max(fc_n, 1),
                smape_full=smape_full, fc_reward=1 - smape_full / 2)


def _evaluate_test(loader=None):
    """Run best model on test set and write prompt+generation+gold to JSONL."""
    if loader is None:
        loader = test_loader
    model.eval()
    results = []
    qa_correct = 0
    qa_total = 0
    forecast_smape_sum = 0.0
    forecast_total = 0
    forecast_parse_ok = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="Test inference"):
            # batch is a List[Dict], same as in compute_loss/generate
            # Evaluate in greedy mode for deterministic test results.
            gens = model.generate(batch, do_sample=False)  # returns List[str] of length len(batch)

            # collect each sample’s I/O
            for sample, gen in zip(batch, gens):
                row = {
                    "pre_prompt": sample["pre_prompt"],
                    "time_series_text": sample["time_series_text"],
                    "post_prompt": sample["post_prompt"],
                    "generated": gen,
                    "gold": sample["answer"],
                }

                if "future" in sample:
                    pred = _parse_forecast(gen)
                    true = sample["future"]
                    if isinstance(true, torch.Tensor):
                        true = true.tolist()
                    parse_ok = len(pred) == HORIZON
                    smape = _smape(pred, true) if parse_ok else None
                    # mse = mae = None
                    # if parse_ok:
                    #     pred_a = np.asarray(pred, dtype=float)
                    #     true_a = np.asarray(true, dtype=float)
                    #     mse = float(np.mean((pred_a - true_a) ** 2))
                    #     mae = float(np.mean(np.abs(pred_a - true_a)))
                    row["task"] = "forecast"
                    row["parse_ok"] = parse_ok
                    row["smape"] = smape
                    # row["mse"] = mse
                    # row["mae"] = mae
                    forecast_total += 1
                    if parse_ok:
                        forecast_parse_ok += 1
                        forecast_smape_sum += smape
                        # forecast_mse_sum += mse
                else:
                    matched = _qa_match(gen, sample["answer"])
                    row["task"] = "qa"
                    row["correct"] = matched
                    qa_total += 1
                    qa_correct += int(matched)

                results.append(row)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n✅  Test predictions saved to {RESULTS_FILE} (n={len(results)})")
    if qa_total:
        print(f"QA accuracy: {qa_correct / qa_total:.4f} ({qa_correct}/{qa_total})")
    if forecast_total:
        parse_rate = forecast_parse_ok / forecast_total
        mean_smape = (
            forecast_smape_sum / forecast_parse_ok if forecast_parse_ok else float("nan")
        )
        print(
            f"Forecast parse rate: {parse_rate:.4f} ({forecast_parse_ok}/{forecast_total})"
        )
        print(f"Forecast mean sMAPE (parsed only): {mean_smape:.6f}")
        # mean_mse = forecast_mse_sum / forecast_parse_ok if forecast_parse_ok else float("nan")
        # print(f"Forecast mean MSE (parsed only): {mean_mse:.6f}")


# ---------------------------
# Training loop
# ---------------------------
def train(seed: int = 0):
    global RESULTS_FILE, CKPT_PATH, BEST_BUDGET_FILE, optimizer, train_loader

    RESULTS_FILE = f"{RESULTS_STEM}_seed{seed}.jsonl"
    CKPT_PATH = f"{CKPT_STEM}_seed{seed}.pt"
    BEST_BUDGET_FILE = f"{BEST_BUDGET_STEM}_seed{seed}.txt"
    curve_path = f"{CURVE_STEM}_seed{seed}.jsonl"
    set_seed(seed)
    print(f"\n===== SFT seed {seed} =====")

    # Fresh optimizer + shuffled train order for this seed
    optimizer = AdamW(param_groups)
    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = merge_data_loaders(
        _split_datasets("train"),
        shuffle=True,
        batch_size=BATCH_SIZE,
        patch_size=PATCH_SIZE,
        generator=g,
    )

    if LOAD_FROM_CKPT:
        ckpt = torch.load(LOAD_FROM_CKPT, map_location=device, weights_only=False)
        model.encoder.load_state_dict(ckpt["encoder_state"])
        model.projector.load_state_dict(ckpt["projector_state"])
        # Non-LoRA baselines: adapters stay randomly initialized (allow_missing)
        model.load_lora_state_from_checkpoint(ckpt, allow_missing=True)
        print(f"Loaded checkpoint from {LOAD_FROM_CKPT}")

    time_limit_s = TIME_LIMIT_S
    if MATCH_RL_BUDGET and os.path.exists(BEST_BUDGET_FILE):
        time_limit_s = float(open(BEST_BUDGET_FILE).read().strip())
        print(f"SFT wall-clock budget: {time_limit_s:.1f}s (from {BEST_BUDGET_FILE})")
    else:
        why = "TIME_LIMIT_S" if not MATCH_RL_BUDGET else "fallback TIME_LIMIT_S"
        print(f"SFT wall-clock budget: {time_limit_s:.1f}s ({why})")

    # Build validation subset with 60 QA and 60 forecast samples
    allb = list(val_loader)  # val_loader yields 1-sample batches
    qa = [b for b in allb if b[0].get("task") != "forecast"][:60]
    fc = [b for b in allb if b[0].get("task") == "forecast"][:60]
    VAL = qa + fc
    os.makedirs("results", exist_ok=True)
    curve = open(curve_path, "w")
    # Evaluate the model on the validation subset for the curve
    m0 = quick_eval(model, VAL)
    print("step 0:", m0)
    curve.write(json.dumps(dict(train_s=0, seed=seed, **m0)) + "\n")
    curve.flush()

    train_s, next_eval, step, epoch = 0.0, EVAL_EVERY_S, 0, 0
    # Keep going until matched RL train_s budget (do not stop on epoch count)
    while train_s < time_limit_s:
        epoch += 1
        g = torch.Generator()
        g.manual_seed(seed + epoch)
        train_loader = merge_data_loaders(
            _split_datasets("train"),
            shuffle=True,
            batch_size=BATCH_SIZE,
            patch_size=PATCH_SIZE,
            generator=g,
        )
        model.train()
        running_loss = 0.0
        n_steps = 0
        prog = tqdm(train_loader, desc=f"Seed {seed} Epoch {epoch}")
        stop = False
        for batch in prog:
            t = time.perf_counter()
            optimizer.zero_grad()
            loss = model.compute_loss(batch)
            loss.backward()
            clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            optimizer.step()
            train_s += time.perf_counter() - t  # eval time not counted

            running_loss += loss.item()
            n_steps += 1
            step += 1
            prog.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{LR_ENCODER:.2e}",
                t=f"{train_s:.0f}/{time_limit_s:.0f}s",
                step=step,
            )

            if train_s >= next_eval or train_s >= time_limit_s:
                # Evaluate the model on the validation subset for the curve
                next_eval += EVAL_EVERY_S
                m = quick_eval(model, VAL)
                print(f"[eval @ {train_s:.0f}s]", m)
                curve.write(
                    json.dumps(dict(train_s=train_s, step=step, seed=seed, **m))
                    + "\n"
                )
                curve.flush()
                model.train()
                if train_s >= time_limit_s:
                    stop = True
                    tqdm.write(
                        f"\nTime budget reached ({time_limit_s:.1f}s); stopping SFT."
                    )
                    break

        if n_steps:
            tqdm.write(f"Epoch {epoch} — train loss: {running_loss / n_steps:.4f}")
        if stop:
            break

    curve.close()
    _save_ckpt(epoch, step)
    tqdm.write(
        f"Training finished in {train_s:.1f}s (budget {time_limit_s:.1f}s); "
        f"steps={step}; saved {CKPT_PATH}; curve {curve_path}.\n"
    )

    eval_loader = merge_data_loaders(
        _split_datasets("test"),
        shuffle=False,
        batch_size=1,
        patch_size=PATCH_SIZE,
    )
    _evaluate_test(eval_loader)


if __name__ == "__main__":
    result_paths = []
    for seed in SEEDS:
        train(seed)
        result_paths.append(f"{RESULTS_STEM}_seed{seed}.jsonl")
    summarize_results_files(result_paths)
