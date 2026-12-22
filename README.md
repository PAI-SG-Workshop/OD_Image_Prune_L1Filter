# OD_Image_Prune_L1Filter

**Phase 2 item `StructuredPruning` - S-verification (works + converges on simple data) on FashionLetters36**

Part of the Physical AI Spider Grid (PAI-SG) Phase 2 series of the Statera Working Group. This repository is at the **S level**: one setting, no tuning, seed 777 (other seeds where listed). It shows that the method runs and converges on the controlled data named above; it is not a benchmark, and differences smaller than the seed spread below are not evidence. The detailed verification (D) is added later.

## Status

| item | function (Taxonomy v0.8) | learning paradigm | evidence_level | S verdict (seed 777) | value |
|---|---|---|---|---|---|
| StructuredPruning | M01 perception.detection | supervised (fine-tune) | adapted | pass | 0.719 mean over 8 seeds (range 0.690 - 0.751) |

## Method

L1-norm filter pruning of 30 % of the inner channels of every BasicBlock (physically removed, 14.43 M -> 11.13 M), then 10 epochs of fine-tuning from the fp32 reference.

Paper: Li et al., Pruning Filters for Efficient ConvNets, ICLR 2017 (arXiv:1608.08710)

## Results (FL36 test, 1,024 images)

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| prune_l1_30 | 777 | pass | mAP50_FL36_36cls | 0.735 | 0.896 -> 0.701 | 0.27 | map50_base=0.578, map50_pruned_no_ft=0.044, params_after=11131705, sec_per_epoch=94.100, peak_vram_gb=0.830 |
| prune_l1_30_s778 | 778 | pass | mAP50_FL36_36cls | 0.707 | 0.884 -> 0.713 | 0.26 | map50_base=0.607, map50_pruned_no_ft=0.027, params_after=11131705, sec_per_epoch=91.100, peak_vram_gb=0.830 |
| prune_l1_30_s779 | 779 | pass | mAP50_FL36_36cls | 0.699 | 0.912 -> 0.726 | 0.28 | map50_base=0.587, map50_pruned_no_ft=0.027, params_after=11131705, sec_per_epoch=97.700, peak_vram_gb=0.830 |
| prune_l1_30_s780 | 780 | pass | mAP50_FL36_36cls | 0.710 | 0.907 -> 0.707 | 0.28 | map50_base=0.591, map50_pruned_no_ft=0.003, params_after=11131705, sec_per_epoch=98.400, peak_vram_gb=0.830 |
| prune_l1_30_s781 | 781 | pass | mAP50_FL36_36cls | 0.751 | 0.856 -> 0.681 | 0.28 | map50_base=0.640, map50_pruned_no_ft=0.022, params_after=11131705, sec_per_epoch=96.000, peak_vram_gb=0.830 |
| prune_l1_30_s782 | 782 | pass | mAP50_FL36_36cls | 0.690 | 0.933 -> 0.722 | 0.28 | map50_base=0.568, map50_pruned_no_ft=0.028, params_after=11131705, sec_per_epoch=95.900, peak_vram_gb=0.830 |
| prune_l1_30_s783 | 783 | pass | mAP50_FL36_36cls | 0.728 | 0.875 -> 0.705 | 0.28 | map50_base=0.601, map50_pruned_no_ft=0.121, params_after=11131705, sec_per_epoch=96.200, peak_vram_gb=0.830 |
| prune_l1_30_s784 | 784 | pass | mAP50_FL36_36cls | 0.735 | 0.876 -> 0.705 | 0.28 | map50_base=0.605, map50_pruned_no_ft=0.004, params_after=11131705, sec_per_epoch=97.100, peak_vram_gb=0.830 |

Reference - fp32 reference:

| run | seed | S verdict | metric | value | loss first 10 % -> last 10 % | GPU-h | details |
|---|---|---|---|---|---|---|---|
| base_fp32 | 777 | pass | mAP50_FL36_36cls | 0.578 | 7.828 -> 0.908 | 0.83 | sec_per_epoch=98.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s778 | 778 | pass | mAP50_FL36_36cls | 0.607 | 7.858 -> 0.893 | 0.83 | sec_per_epoch=98.800, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s779 | 779 | pass | mAP50_FL36_36cls | 0.587 | 7.513 -> 0.915 | 0.81 | sec_per_epoch=97.000, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s780 | 780 | pass | mAP50_FL36_36cls | 0.591 | 7.302 -> 0.915 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s781 | 781 | pass | mAP50_FL36_36cls | 0.640 | 7.760 -> 0.852 | 0.86 | sec_per_epoch=102.600, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s782 | 782 | pass | mAP50_FL36_36cls | 0.568 | 7.293 -> 0.925 | 0.84 | sec_per_epoch=100.500, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s783 | 783 | pass | mAP50_FL36_36cls | 0.601 | 7.605 -> 0.879 | 0.84 | sec_per_epoch=100.400, peak_vram_gb=0.840, params=14434489 |
| base_fp32_s784 | 784 | pass | mAP50_FL36_36cls | 0.605 | 8.330 -> 0.880 | 0.85 | sec_per_epoch=100.900, peak_vram_gb=0.840, params=14434489 |

S verdict rule: completed; training loss of the last 10 % of the steps <= 0.8 x the first 10 % (1.05 for a fine-tune that starts from a converged model, 0.95-1.0 for adaptation); value >= the job's minimum (stored in `results/<run>/result.json`). `loss.jsonl` holds every step.

## Weights (Release v1.0)

| file | run | SHA-256 |
|---|---|---|
| prune_l1_30_pruned_full.pt | prune_l1_30 | `6bbe49784436585f588f4bac24a4a0010036f6b388fba30ee39327cdb3a075d9` |

## Reproduce

```bash
git clone https://github.com/Statera-Workshop/OD_Image_1-Stage_CenterNet od_repo && git -C od_repo checkout f323948   # FL36 generator + detector code
export P2_ROOT=$PWD/p2 P2_OD_REPO=$PWD/od_repo   # FL36: generate with od_repo/data_processing_fl36.py into $P2_ROOT/datasets
cd code && python data_prep.py fl36c && python data_prep.py semseg   # derived FL36-C / FL36_SemSeg
python det_train.py --method prune --name prune_l1_30 --epochs 10 --lr 0.0001 --init $P2_ROOT/results/base_fp32/model.pth
```

Environment of the results: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4, torchvision 0.20.1. Detector, data, loss, post-processing and mAP50 come unchanged from Statera-Workshop/OD_Image_1-Stage_CenterNet (commit f323948); `code/` adds only the method and the per-step loss log.

## Limitations

- S level: one seed per row, no hyper-parameter search, short schedules (CenterNet 30 epochs; official 140).
- The data are small and controlled; nothing here is a robot, Jetson or driving-stack result.
- Laptop GPU numbers (time, memory) are for reference only.
- The pruned model changes the architecture, so the whole module is saved. Load it with the OD repository and `code/` on the path: `PYTHONPATH=od_repo:code python -c "import torch; m = torch.load('prune_l1_30_pruned_full.pt', weights_only=False)"` (11.13 M parameters).
