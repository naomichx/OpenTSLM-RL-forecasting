## Modified from supervised_ft.py

import copy
import json
import os
import time
from typing import List
import warnings
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()
warnings.filterwarnings("ignore", message=".*pad_token_id.*")
from forecasting_dataset import HORIZON, ForecastingDataset
from opentslm.model.llm.OpenTSLM import OpenTSLM
from opentslm.model_config import (
    GRAD_CLIP_NORM,
    PATCH_SIZE,
    WEIGHT_DECAY,
)
from opentslm.time_series_datasets.TSQADataset import TSQADataset
from supervised_ft import (
    take_subset,
    merge_data_loaders,
    _parse_forecast,
    _qa_match,
    _smape,
    quick_eval,
    set_seed,
    summarize_results_files,
    MAX_TSQA,
    MAX_FORECAST,
    device,
)


SEEDS = [0, 1, 2]
USE_LORA = False
RL_FROM_HF = False # False = start from checkpoints/ckpt_sft_mixed_hf_bs1.pt True = start from pretrained Llama only
_INIT = "_from_hf" if RL_FROM_HF else "_from_sft"
BATCH_SIZE = 1
GRPO_SAMPLES = 8
BETA_GRPO = 0.1
KL_GRPO = 0.04
RL_LR_ENCODER, RL_LR_PROJECTOR = 5e-6, 2e-6 #lower learning rate for RL finetuning / # Constant LR (no scheduler)

EVAL_EVERY_S = 180  # evaluate every 3 min of TRAINING time
MAX_TRAIN_S = 1000  # wall-clock cap (train_s)


# Stems follow supervised_ft.USE_LORA (_SUFFIX → "_lora")
_SUFFIX = "_lora" if USE_LORA else ""
RESULTS_STEM = f"results_test/rl_mixed_hf_bs1{_INIT}{_SUFFIX}"
CURVE_STEM = f"results_test/rl_curve{_INIT}{_SUFFIX}"
BUDGET_STEM = f"results_test/rl_best_train_seconds{_INIT}{_SUFFIX}"
RESULTS_FILE = f"results_test/{RESULTS_STEM}_seed0.jsonl"

CKPT_STEM = f"checkpoints_test/ckpt_rl_mixed_hf_bs1{_INIT}{_SUFFIX}"
CKPT_PATH = f"checkpoints_test/{CKPT_STEM}_seed0.pt"
LOAD_FROM_CKPT = (
    None if RL_FROM_HF else "checkpoints_test/ckpt_sft_mixed_hf_bs1.pt"
)

REPO_ID = "OpenTSLM/llama-3.2-1b-tsqa-sp"

# ---------------------------
# Model
# ---------------------------
print(
    f"Using device: {device} | LoRA={USE_LORA} | "
    f"start={'HF' if RL_FROM_HF else LOAD_FROM_CKPT}"
)
model = OpenTSLM.load_pretrained(
    REPO_ID,
    enable_lora=USE_LORA,
    device=device,
)

# Ref model for GRPO baseline
ref_model = OpenTSLM.load_pretrained(
    REPO_ID,
    enable_lora=USE_LORA,
    device=device,
)
for p in ref_model.parameters():
    p.requires_grad = False
ref_model.eval()  # eval mode for ref model

# Freeze base LLM only when LoRA is off. With LoRA, adapters must stay trainable.
if not USE_LORA:
    for p in model.llm.parameters():
        p.requires_grad = False


param_groups = [
    {
        "params": list(model.encoder.parameters()),
        "lr": RL_LR_ENCODER,
        "weight_decay": WEIGHT_DECAY,
    },
    {
        "params": list(model.projector.projector.parameters()),
        "lr": RL_LR_PROJECTOR,
        "weight_decay": WEIGHT_DECAY,
    },
]
if USE_LORA:
    param_groups.append(
        {
            "params": model.get_lora_parameters(),
            "lr": RL_LR_PROJECTOR,
            "weight_decay": WEIGHT_DECAY,
        }
    )
print(
    f"Results: {CURVE_STEM}_seed*.jsonl | {BUDGET_STEM}_seed*.txt | "
    f"{CKPT_STEM}_seed*.pt | MAX_TRAIN_S={MAX_TRAIN_S} | seeds={SEEDS}"
)

# Fresh HF encoder/projector for each from_hf seed (import-time weights)
_HF_ENCODER_SD = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
_HF_PROJECTOR_SD = {
    k: v.detach().cpu().clone() for k, v in model.projector.state_dict().items()
}

optimizer = AdamW(param_groups)  # recreated per seed in train()

# ---------------------------
# Data loaders
# ---------------------------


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

# ---------------------------
# Reward function
# ---------------------------

def compute_reward(batch, response):
    """Task rewards mapped to roughly [0, 1] so QA and forecast share a scale.

    Before (mismatched): forecast ≈ [-2.5, 0] (−sMAPE), QA ∈ {0, 1}.
    After: forecast parsed = 1 - sMAPE/2 ∈ [0, 1]; parse fail = 0; QA ∈ {0, 1}.
    """
    rewards = []
    for sample, resp in zip(batch, response):
        if sample.get("task") == "forecast":
            true = sample["future"]
            if isinstance(true, torch.Tensor):
                true = true.tolist()
            pred = _parse_forecast(resp)
            if len(pred) == HORIZON:
                # 1 - sMAPE/2 maps sMAPE∈[0,2] → reward∈[0,1]
                rewards.append(1.0 - _smape(pred, true) / 2.0)
                # rewards.append(-_smape(pred, true))  # old scale
                # mse = float(np.mean((np.asarray(pred) - np.asarray(true)) ** 2))
                # rewards.append(-mse)
            else:
                rewards.append(0.0)  # as bad as worst sMAPE (=2 → reward 0)
                # rewards.append(-2.5)  # old parse-fail penalty
        else:
            true = sample["answer"]
            matched = _qa_match(resp, true)
            rewards.append(float(int(matched)))
    return rewards


def _save_best(step: int, score: float):
    """Save best policy (encoder/projector + LoRA if enabled)."""
    ckpt = {
        "encoder_state": model.encoder.state_dict(),
        "projector_state": model.projector.state_dict(),
        "step": int(step),
        "fc_reward": float(score),
    }
    model.save_lora_state_to_checkpoint(ckpt)
    torch.save(ckpt, CKPT_PATH)


def _load_best():
    """Load best policy from CKPT_PATH into model."""
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.encoder.load_state_dict(ckpt["encoder_state"])
    model.projector.load_state_dict(ckpt["projector_state"])
    model.load_lora_state_from_checkpoint(ckpt, allow_missing=True)
    print(f"Loaded best ckpt from {CKPT_PATH} (step={ckpt.get('step')})")


def _sync_lora_to_ref():
    """Copy policy LoRA weights into frozen ref (same init for KL)."""
    if not USE_LORA:
        return
    buf = {}
    model.save_lora_state_to_checkpoint(buf)
    ref_model.load_lora_state_from_checkpoint(buf, allow_missing=False)
    for p in ref_model.parameters():
        p.requires_grad = False
    ref_model.eval()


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
            gens = model.generate(batch, do_sample=False, max_new_tokens=50)
            for sample, gen in zip(batch, gens):
                row = {
                    "pre_prompt": sample["pre_prompt"],
                    "time_series_text": sample["time_series_text"],
                    "post_prompt": sample["post_prompt"],
                    "generated": gen,
                    "gold": sample["answer"],
                }
                if sample.get("task") == "forecast":
                    pred = _parse_forecast(gen)
                    true = sample["future"]
                    if isinstance(true, torch.Tensor):
                        true = true.tolist()
                    parse_ok = len(pred) == HORIZON
                    smape = _smape(pred, true) if parse_ok else None
                    # mse = (
                    #     float(np.mean((np.asarray(pred) - np.asarray(true)) ** 2))
                    #     if parse_ok
                    #     else None
                    # )
                    row["task"] = "forecast"
                    row["parse_ok"] = parse_ok
                    row["smape"] = smape
                    # row["mse"] = mse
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


def compute_loss_RL_(sample, prediction, advantage):
    """GRPO clipped surrogate + KL to SFT ref.

    ratio = π_θ / π_old with π_old = sampling policy (model at rollout time).
    On-policy (generate then one update): π_old ≈ π_θ before step → ratio ≈ 1.
    KL uses π_ref = frozen SFT ref_model (not the ratio denominator).
    logp ≈ -mean_CE.
    """
    sample = copy.copy(sample)  # don't mutate the batch dict
    eos = model.get_eos_token() or ""
    if eos and not prediction.endswith(eos):
        prediction = prediction + eos
    sample["answer"] = prediction

    # π_old: policy that produced the rollout (current model, no grad)
    with torch.no_grad():
        ce_old = model.compute_loss([sample])
        ce_ref = ref_model.compute_loss([sample])  # SFT ref for KL only

    ce_new = model.compute_loss([sample])  # π_θ; has grad

    # mean-CE scaling: logp ≈ -ce  →  ratio = exp(logp_new - logp_old)
    ratio = torch.exp(-ce_new + ce_old)
    adv = torch.as_tensor(float(advantage), device=ce_new.device, dtype=ce_new.dtype)
    clipped = torch.clamp(ratio, 1.0 - BETA_GRPO, 1.0 + BETA_GRPO)
    pg_loss = -torch.min(ratio * adv, clipped * adv)
    # Approximate KL(π_θ || π_ref) on the sampled completion
    approx_kl = ce_ref - ce_new
    loss = pg_loss + KL_GRPO * approx_kl
    return loss


def answer_logprobs(m, sample, text):
    """Per-token log π(a_t | prompt, a_<t). Inspired by OpenTSLMSP.compute_loss().

    LMs are autoregressive: π(a|x)= Π_t π(a_t | x, a_<t).
    To score the answer in one forward pass we must feed answer tokens as input
    (teacher forcing), then read the logits that predict each next answer token:
      [prompt x | a1 a2 ... aA]  ->  logits at last prompt pos predict a1, etc.
    """
    prompt_embeds, prompt_mask = m.pad_and_apply_batch([sample])
    ans = m.tokenizer([text], return_tensors="pt").to(m.device)  # same as compute_loss
    ans_emb = m.llm.get_input_embeddings()(ans.input_ids)
    # Concat prompt + answer: answer must be in the input to condition on a_<t
    emb = torch.cat([prompt_embeds, ans_emb], dim=1)
    # attention_mask: 1=real token, 0=pad (pads must not attend / be attended as content)
    mask = torch.cat([prompt_mask, ans.attention_mask], dim=1)
    logits = m.llm(inputs_embeds=emb, attention_mask=mask).logits
    L = prompt_embeds.size(1)
    # Causal shift: logits[:, L-1:-1] aligns with answer tokens ans.input_ids
    lp = F.log_softmax(logits[:, L - 1 : -1].float(), dim=-1)
    return lp.gather(-1, ans.input_ids.unsqueeze(-1)).squeeze(-1)[0]  # [A]


def compute_loss_RL(sample, prediction, advantage):
    eos = model.get_eos_token() or ""
    text = prediction if prediction.endswith(eos) else prediction + eos
    # Compute the log-probability of the generated answer using the model
    # [log π(a_1), log π(a_2), ..., log π(a_A)]
    logp = answer_logprobs(model, sample, text)
    with torch.no_grad():
        # [log π_ref(a_1), log π_ref(a_2), ..., log π_ref(a_A)]
        ref_logp = answer_logprobs(ref_model, sample, text)
    d = ref_logp - logp
    kl = (torch.exp(d) - d - 1).mean()           # k3 estimator for GRPO, always >= 0
    # REINFORCE/GRPO loss: -(advantage * logp).mean() + KL_GRPO * kl
    # could be replaced by PPO/GRPO loss: -(min(advantage * ratio, clip(rt, 1-eps, 1+eps)A).mean() + KL_GRPO * kl
    return -(float(advantage) * logp).mean() + KL_GRPO * kl


# ---------------------------
# Training loop with RL - GRPO approach
# ---------------------------
def train(seed: int = 0):
    global RESULTS_FILE, CKPT_PATH, optimizer, train_loader

    RESULTS_FILE = f"{RESULTS_STEM}_seed{seed}.jsonl"
    CKPT_PATH = f"{CKPT_STEM}_seed{seed}.pt"
    curve_path = f"{CURVE_STEM}_seed{seed}.jsonl"
    budget_path = f"{BUDGET_STEM}_seed{seed}.txt"
    set_seed(seed)
    print(f"\n===== RL seed {seed} =====")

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
        for m in (model, ref_model):
            m.encoder.load_state_dict(ckpt["encoder_state"])
            m.projector.load_state_dict(ckpt["projector_state"])
            m.load_lora_state_from_checkpoint(ckpt, allow_missing=True)
        print(f"Loaded SFT checkpoint from {LOAD_FROM_CKPT} into model + ref_model")
    else:
        # Reset to HF SP each seed (do not continue from previous seed's RL)
        for m in (model, ref_model):
            m.encoder.load_state_dict(_HF_ENCODER_SD)
            m.projector.load_state_dict(_HF_PROJECTOR_SD)
        print("Starting from HF pretrained SP weights (no mixed-SFT ckpt)")
    _sync_lora_to_ref()  # identical LoRA init on policy + ref before RL
    model.eval()  # dropout is 0; keeps behaviour identical everywhere

    allb = list(val_loader)  # val_loader yields 1-sample batches
    qa = [b for b in allb if b[0].get("task") != "forecast"][:60]
    fc = [b for b in allb if b[0].get("task") == "forecast"][:60]
    VAL = qa + fc
    os.makedirs("results", exist_ok=True)
    print(f"Writing curve={curve_path} budget={budget_path} ckpt={CKPT_PATH}")
    curve = open(curve_path, "w")

    m0 = quick_eval(model, VAL)
    print("step 0:", m0)
    best, best_s = m0["fc_reward"], 0.0
    _save_best(0, best)
    curve.write(json.dumps(dict(train_s=0, seed=seed, **m0)) + "\n")
    curve.flush()

    train_s, next_eval, step = 0.0, EVAL_EVERY_S, 0
    while train_s < MAX_TRAIN_S:
        for batch in train_loader:
            t = time.perf_counter()
            sample = batch[0]
            # G copies of ONE prompt: identical length, so no padding
            with torch.no_grad():
                outs = model.generate(
                    [sample] * GRPO_SAMPLES,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    top_k=0,
                    max_new_tokens=50,
                )
            r = np.array(compute_reward([sample] * GRPO_SAMPLES, outs))
            if r.std() > 1e-6:  # skip zero-signal groups
                adv = (r - r.mean()) / (r.std() + 1e-4)
                optimizer.zero_grad()
                for o, a in zip(outs, adv):
                    (compute_loss_RL(sample, o, a) / GRPO_SAMPLES).backward()
                clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
            train_s += time.perf_counter() - t  # evaluation time is NOT counted
            step += 1
            if step % 10 == 0:
                print(
                    f"step {step} | {train_s / step:.1f}s/step | train_s={train_s:.0f} | "
                    f"task={sample.get('task', 'qa')} r={r.mean():.3f}"
                )

            if train_s >= next_eval or train_s >= MAX_TRAIN_S:
                next_eval += EVAL_EVERY_S
                m = quick_eval(model, VAL)
                print(f"[eval @ {train_s:.0f}s]", m)
                curve.write(
                    json.dumps(dict(train_s=train_s, step=step, seed=seed, **m)) + "\n"
                )
                curve.flush()
                if m["fc_reward"] > best + 1e-3:
                    best, best_s = m["fc_reward"], train_s
                    _save_best(step, best)
                if train_s >= MAX_TRAIN_S:
                    break
        else:
            continue  # finished epoch without hitting budget → next epoch
        break  # hit MAX_TRAIN_S

    curve.close()
    with open(budget_path, "w") as f:
        f.write(f"{max(best_s, 300.0):.1f}\n")  # floor of 5 min if RL never improved
    print(f"best fc_reward={best:.4f} at train_s={best_s:.0f} (seed={seed})")
    _load_best()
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
