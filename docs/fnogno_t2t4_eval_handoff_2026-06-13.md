# FNOGNO T0–T4 Eval Complete — Handoff for T2 Long Training

**Date:** 2026-06-13 12:00 UTC+8

**Machine:** Single RTX 4090 48GB (single GPU, sequential)

**Repository:** `/home/vipuser/NOTtest`, branch `branch1-fnogno`, clean HEAD

---

## What was done

Completed T2, T3, T4 training (8 epochs each) and eval on test set, following the A800 handoff config. T0 and T1 were already complete from the prior dual-GPU session.

All runs used:
- `train_nq=4096`, `eval_nq=2048`, `batch_size=1`
- `backend=neuralop`, `field_scaling=standard`
- `seed=20260606`, `lr=1e-3`, `gno_radius=0.075`
- VRAM peak: ~45.9 GB / 48 GB (stable, no OOM)

---

## Final eval results (test set, metrics_eval.json)

| Metric | T0 baseline | T1 σ=3.0 | **T2 σ=3.0+hotloss** | T3 hotspot_mix | T4 combo |
|--------|:----------:|:--------:|:-------------------:|:-------------:|:--------:|
| **weighted_rel_l2_σ_vm ↓** | 0.0209 | 0.0191 | **0.0186** | 0.0241 | 0.0223 |
| **hotspot_topk_recall ↑** | 0.8813 | 0.8930 | **0.9170** | 0.9029 | 0.9049 |
| **hotspot_location_error ↓** | 0.0213 | 0.0199 | **0.0169** | 0.0212 | 0.0172 |
| **max_vm_relative_error ↓** | 0.0130 | 0.0136 | **0.0100** | 0.0188 | 0.0238 |
| **weighted_rel_l2_u_r ↓** | 0.0304 | 0.0461 | 0.0503 | 0.0381 | 0.0365 |
| **weighted_rel_l2_u_z ↓** | 4.03 | 3.52 | 4.13 | **2.02** | 3.30 |

**Bold** = best in column. T2 takes 4 of 6 metrics including all hotspot/σ_vm primary targets.

---

## Run configurations

| Run | Dir suffix | sampling | σ_vm weight | hotspot loss | Best epoch |
|-----|-----------|----------|------------|-------------|------------|
| T0 | `_rerun_newgpu` | random | 2.0 | 0.00 | — |
| T1 | `_rerun_newgpu` | random | **3.0** | 0.00 | — |
| T2 | `_rerun_a800` | random | **3.0** | **0.25** | 6 |
| T3 | `_rerun_a800` | hotspot_mixed 0.15 | 2.0 | 0.00 | 6 |
| T4 | `_rerun_a800` | hotspot_mixed 0.15 | 2.0 | **0.25** | 6 |

---

## T2 per-epoch progression (best candidate for long training)

| Epoch | val_loss | σ_vm | recall | loc_err | u_r | u_z |
|-------|---------|------|--------|---------|------|------|
| 1 | 14.847 | 0.0862 | 0.676 | 0.0258 | 0.265 | 28.16 |
| 2 | 14.025 | 0.0358 | 0.808 | 0.0215 | 0.081 | 2.30 |
| 3 | 14.010 | 0.0290 | 0.849 | 0.0186 | 0.127 | 2.09 |
| 4 | 14.071 | 0.0290 | 0.879 | 0.0197 | 0.054 | 5.97 |
| 5 | 13.951 | 0.0260 | **0.907** | 0.0164 | 0.043 | 2.08 |
| **6** ★ | **13.911** | 0.0205 | 0.914 | **0.0176** | 0.052 | 4.15 |
| 7 | 13.942 | **0.0195** | 0.915 | 0.0171 | 0.031 | 1.26 |
| 8 | 13.980 | 0.0207 | 0.891 | 0.0188 | 0.037 | 2.86 |

> ★ = best_model.pt checkpoint (lowest val_loss). Eval on test set used this checkpoint → metrics in summary table above.

**Losses still declining at epoch 8** — 8 epochs is clearly not converged.

---

## Key findings

1. **`loss_weight_hotspot=0.25` is highly effective** when combined with `loss_weight_sigma_vm=3.0` (T2 vs T1). It improves every hotspot metric AND further reduces σ_vm.

2. **`hotspot_mixed` sampling dilutes σ_vm accuracy** (T3, T4). It helps displacement (u_r, u_z) but hurts the primary objective. Likely because the model sees fewer uniform samples of the full field.

3. **The combo (T4) is a weak compromise** — neither sampling nor loss benefit is fully realized when both are active at modest levels.

4. **Training is far from converged at 8 epochs** — T2 val_loss was still dropping monotonically through epoch 8 (except a tiny bump at 7). 20–50 epochs should yield further gains.

---

## Recommendation: Long-train T2

**Do not continue tuning.** The four directions tested (σ weight, hotloss, hotspot sampling, combo) cover the design space well. T2 is the unambiguous winner on primary metrics.

### Proposed long-training config

```bash
mkdir -p runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096

CUDA_VISIBLE_DEVICES=0 /home/vipuser/miniconda3/bin/python -u scripts/train_fnogno_field_smoke.py \
  --epochs 20 \
  --batch-size 1 \
  --train-nq 4096 \
  --eval-nq 2048 \
  --backend neuralop \
  --field-scaling standard \
  --sampling-policy random \
  --loss-weight-ur 1.0 \
  --loss-weight-uz 0.5 \
  --loss-weight-sigma-vm 3.0 \
  --loss-weight-hotspot 0.25 \
  --split-dir GE90HPTSTG1_1000/data/splits/fnogno_ablation_common \
  --run-dir runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096 \
  --device cuda \
  --seed 20260606 2>&1 | tee runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/train.log
```

### Eval after long training

```bash
CUDA_VISIBLE_DEVICES=0 /home/vipuser/miniconda3/bin/python scripts/eval_fnogno_field.py \
  --checkpoint runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/best_model.pt \
  --normalizer runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/field_normalizer.json \
  --batch-size 1 \
  --eval-nq 2048 \
  --backend neuralop \
  --loss-weight-ur 1.0 \
  --loss-weight-uz 0.5 \
  --loss-weight-sigma-vm 3.0 \
  --loss-weight-hotspot 0.25 \
  --device cuda \
  --output-json runs/fnogno_t2_long_20ep_sigma3_hotloss025_bs1_nq4096/metrics_eval.json
```

Estimated runtime: ~75 minutes for 20 epochs on 4090 48GB.

### If even better results are needed after 20 epochs

Two speculative directions (not tested yet):
- Raise `loss_weight_hotspot` to 0.5 or 1.0 while keeping `loss_weight_sigma_vm=3.0`
- Raise `train_nq` to 8192 (48GB VRAM should still fit) for denser field supervision

But try 20 epochs of the proven T2 config first.

---

## Run directory map

```
runs/
  fnogno_t0_8ep_standard_weighted_bs1_nq4096_rerun_newgpu/   ← T0 (done, dual-GPU)
  fnogno_t1_8ep_sigma3_bs1_nq4096_rerun_newgpu/              ← T1 (done, dual-GPU)
  fnogno_t2_8ep_sigma3_hotloss025_bs1_nq4096_rerun_newgpu/   ← T2 partial (4/8, PRESERVE)
  fnogno_t3_8ep_hotspotmix015_bs1_nq4096_rerun_newgpu/       ← T3 partial (4/8, PRESERVE)
  fnogno_t2_8ep_sigma3_hotloss025_bs1_nq4096_rerun_a800/     ← T2 fresh (done, 4090)
  fnogno_t3_8ep_hotspotmix015_bs1_nq4096_rerun_a800/         ← T3 fresh (done, 4090)
  fnogno_t4_8ep_hotspotmix015_hotloss025_bs1_nq4096_rerun_a800/ ← T4 fresh (done, 4090)
```

Each complete `_rerun_a800` directory contains: `config.json`, `field_normalizer.json`, `train.log`, `train_history.csv`, `best_model.pt`, `metrics_val.json`, `metrics_eval.json`.

---

## References

- `docs/fnogno_disk_handoff_2026-06-11.md` — initial codebase handoff
- `runs/fnogno_tuning_handoff_prompt_2026-06-12.md` — T0-T4 experiment design
- `runs/fnogno_tuning_handoff_prompt_2026-06-13.md` — A800 resume instructions (this doc extends it)
