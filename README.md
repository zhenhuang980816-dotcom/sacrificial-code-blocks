# A Visual Token Communication Scheme Based on Sacrificial Code Blocks Under URLLC Preemption

**Author:** Huang Zhen | **Last modified:** 2026-12-10

This repository contains the simulation code of TokYield, the result files behind the paper, and the scripts that reproduce every number, table and result figure of the paper. In TokYield, a base station (BS) sends visual token frames (LlamaGen VQ-16 tokens, 24 x 24 per frame, 48 code blocks of 12 tokens) to eMBB users while URLLC traffic preempts code blocks inside the slot, and the user repairs the erased tokens with a generative model (Halton-MaskGIT). TokYield consists of three parts:

| Part | Paper | Code |
| --- | --- | --- |
| Repair cost of the tiles: exact repair costs and BS-side costs of every 3 x 4 tile, and the cost estimator that predicts the BS-side costs from four passes of the generative model | Section III-A, (6), (7), (9) to (11) | `tokyield/cost_tables.py`, `tokyield/features.py`, `tokyield/cost_estimator.py` |
| Sacrificial code block layout: the S = 6s cheapest tiles whole in sacrificial blocks, placed in the snake order, the other tokens interleaved, signalled by a 48-bit bitmap | Sections III-B and III-D, (12) to (14), (18) | `tokyield/layout.py` (`sac_layout`) |
| Cost-ordered preemption: the demand of a mini-slot served from the sacrificial blocks first, by cost (rule (16)); TokYield-CSI weights the costs by the block error rates (rule (17)) | Section III-C, (15) to (17) | `tokyield/sim_main.py` (`Sim3.sac`), `tokyield/sim_link.py` (`Sim4.sac`), `tokyield/sim_fading.py` (`Sim4F.sac_u`) |

Every simulated frame is decoded with the real tokenizer and repaired with the real generative model; the URLLC arrivals, the code block errors and the preemption are simulated. The damage (5) is the DINOv2-S distance between the error-free and the repaired decoding (LPIPS as a second metric).

## Contents

| Path | Content |
| --- | --- |
| `tokyield/layout.py` | Spatial, interleaved and sacrificial layouts, the farthest-point order of SPR, the paired bootstrap |
| `tokyield/sim_base.py` | Slot model of Section II (U = 4 users, T = 6 mini-slots, P = 8 blocks per user and mini-slot, W = 2 blocks per URLLC packet) with the content-agnostic and content-aware schemes; reference curves of the depth calibration |
| `tokyield/sim_main.py` | Main evaluation (Table I, Figs. 3 to 5, lower part of Table IV): TokYield with rule (16), PI, IL-PI, PI-CBG and IL-PI-CBG; calibration of the depth s |
| `tokyield/sim_link.py` | Runs with other block error rates, numbers of users and packet sizes, heterogeneous receivers, the ablations of Table IV and the IMP row of Table I |
| `tokyield/sim_fading.py` | Frequency-selective fading with TokYield-CSI (Table III, Fig. 6(b)) and the importance measures of Section V-C |
| `tokyield/sim_size.py` | Code blocks of 6 and 24 tokens and slots of 4, 8 and 12 mini-slots (Table III) |
| `tokyield/sim_rule.py` | Rule (17) against rule (16) in the draws of Table I |
| `tokyield/long_codeword.py`, `tokyield/long_codeword_load.py` | The long-codeword baseline LC with the NR preemption indication and with exact erasure (Table I) |
| `tokyield/bler.py`, `tokyield/ldpc.py`, `tokyield/channel.py` | Rate-1/2 IRA LDPC code (K = 184, N = 368), QPSK, block error rates of the operating points and of punctured blocks |
| `tokyield/models.py`, `tokyield/context.py`, `tokyield/prepare.py` | LlamaGen VQ-16, Halton-MaskGIT-L, DINOv2-S, CLIP ViT-B/32 and LPIPS; cached repair and damage evaluation; image sets |
| `tokyield/importance.py`, `tokyield/importance_check.py` | Attention rollout, integrated gradients and occlusion importance per tile; occlusion importance against the BS-side cost |
| `tokyield/timing.py`, `tokyield/visual.py` | Table V times; the visual example of Fig. 8 |
| `tokyield/analysis.py` | Supported loads (8), gains, bootstrap intervals, the factors of Table II and the resource ratio Q of (27) |
| `tokyield/additivity.py`, `tokyield/retx_select.py` | The additive prediction (19) under load (Section V-B); random and cost-selected frames of the CBG retransmission (rows Q and Q_sel of Table I) |
| `tokyield/names.py` | Map from the scheme names inside the result files to the names of the paper |
| `paper_tools/` | `paper_numbers.py` (every number of Tables I to V and of the text, with its location), `figures.py` (Figs. 3 to 8), `paper_common.py`, `paper_style.py` |
| `run/` | The commands of every experiment, numbered in the order in which they run |
| `paper_results/` | The result files that the paper uses (see `paper_results/README.md`) |
| `tests/` | Unit tests on the CPU without data or weights |
| `third_party/` | LlamaGen VQ model and Halton-MaskGIT transformer (MIT, see the `SOURCE.md` and `LICENSE` files there) |

Scheme names inside the result files differ from the paper in a few places: `SACN` (Table I runs) and `SAC-idx` (link-level runs) are TokYield, `SAC-idx-csi-u` is TokYield-CSI, `PI0`, `IL-PI0`, `PI1`, `IL-PI1` are PI, IL-PI, PI-CBG, IL-PI-CBG, `ORC` is CA-ORC, and a name ending in `0` at load 0 is the zero-load floor of a layout. `tokyield/names.py` lists all of them.

## Environment

The runs of the paper used Python 3.12 on 32 GB NVIDIA V100 GPUs with PyTorch 2.9.1 (CUDA 12.6), torchvision 0.24.1, transformers 5.19.0, NumPy 2.5.2, Matplotlib 3.11.2, Pillow 12.3.0, lpips 0.1.4 and einops 0.8.1.

```bash
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126   # the wheel of your CUDA version
pip install -r requirements.txt
```

`paper_tools/` and `tests/` run on a CPU. Every simulation step needs one GPU.

## Data and weights

Neither the images nor the weights are part of this repository.

| Item | Source | Location |
| --- | --- | --- |
| ImageNetV2 matched-frequency | [vaishaal/ImageNetV2](https://huggingface.co/datasets/vaishaal/ImageNetV2) | `data/imagenetv2/<class index>/<file>` |
| COCO val2017 | [cocodataset.org](https://cocodataset.org/#download) | `data/coco/<file>` |
| LlamaGen VQ-16 tokenizer `vq_ds16_c2i.pt` | [FoundationVision/LlamaGen](https://huggingface.co/FoundationVision/LlamaGen) | `weights/` |
| Halton-MaskGIT-L `ImageNet_384_large.pth` | [llvictorll/Halton-MaskGIT](https://huggingface.co/llvictorll/Halton-MaskGIT) | `weights/` |
| CLIP ViT-B/32 | [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32) | `weights/clip-vit-base-patch32/` |
| DINOv2-S | [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) | `weights/dinov2-small/` |
| LPIPS (AlexNet) | the `lpips` package and the torchvision AlexNet weights | `$TORCH_HOME` |

The image sets of the paper (Section V-A) are built by `run/01_prepare.sh`: the first file of every ImageNetV2 class (1000 images; calibration of the depth and training of the cost estimator), the second file of 400 classes (main evaluation; `paper_results/images/imagenetv2_second.txt`), the third file of the same 400 classes (test images of the cost estimator; `paper_results/images/imagenetv2_third.txt`), and the first 400 COCO val2017 files in sorted order. The folders are set in `run/env.sh` (`DATA`, `TOKYIELD_WEIGHTS`, `TOKYIELD_WORK`, `OUT`).

## Reproducing the numbers, tables and figures

From the stored results, on a CPU:

```bash
bash run/00_tests.sh                 # unit tests
bash run/paper.sh                    # every number of the paper (paper_numbers.json) and Figs. 3 to 8 (figures/)
bash run/paper.sh --recompute        # the same after rebuilding paper_results/derived/ from the simulation outputs
```

`paper_numbers.py` prints every table row in the LaTeX form of the paper and every number of the text inside its sentence, with the section, abstract, introduction or conclusion where it appears. Statements with "about" carry the rounding rule they satisfy. Where the numbers come from:

| Item | Stored result files | Derived by |
| --- | --- | --- |
| Table I, rows RND to CA-ORC, Gain, Gain (LPIPS) | `table1/inv2.npz`, `table1/coco.npz` | `analysis.table1` |
| Table I, row IMP | `table1/imp_inv2.npz`, `table1/imp_coco.npz` | `analysis.build` (load relative to RND in its own draws) |
| Table I, rows LC and LC, exact erasure | `lc/lc_bler.json`, `lc/lc_fail.npz` | `long_codeword_load.py` |
| Table I, row Gain (est. costs) | `table1/third.npz`, `table1/coco_est.npz` | `analysis.metric_gain` |
| Table I, rows Q and Q_sel; Fig. 5 | `table1/*.npz`, `costs/tables_*.npz` | `analysis.pi_q`, `retx_select.py` |
| Table II | `table1/*.npz` | `analysis.factors` |
| Table III | `link/e2.npz`, `sizes/e7.npz`, `fading/e3f_bf*.npz` | `analysis.g4_cfgs`, `analysis.g6_cfgs`, `analysis.fading` |
| Table IV | `link/e6.npz` (upper part), `table1/third.npz` (lower part) | `analysis.g4_cfgs`, `analysis.metric_gain` |
| Table V | `timing/timing.json` | `timing.py` |
| Fig. 3 | `costs/tables_*.npz`, `table1/inv2.npz` | `figures.py fig3` |
| Fig. 4 | `table1/inv2.npz` | `figures.py fig4` |
| Fig. 6 | `link/e2.npz`, `table1/inv2.npz`, `fading/e3f_bf0.1.npz` | `figures.py fig6` |
| Fig. 7 | `link/e2.npz`, `link/e4.npz`, `link/e5.npz` | `figures.py fig7` |
| Fig. 8 | `visual/` | `figures.py fig8` |
| Text of Section V | the files above, `rule/*.npz`, `fading/e6sim.npz`, `validation/importance_check.json` | `analysis.rule_summary`, `additivity.py` and `paper_numbers.py` |

The supported load (8) is found by linear interpolation of the damage curve on the loads 0, 2, 4, 8, 16 and 32 %, the targets D\*\_4 and D\*\_8 are the damages of RND at 4 % and 8 %, the load of TokYield deducts the bitmap share h = 1.45 % of (18), and the 95 % intervals use 10000 paired bootstrap resamples of the slots (seed 20261103).

## Rerunning the simulations

The scripts write the layout of `paper_results/` into `$OUT` (default `runs/`), so the numbers and figures of a rerun follow from `bash run/13_analysis.sh`:

```bash
bash run/01_prepare.sh               # image sets and their tokens
bash run/02_block_error_rates.sh     # block error rates of the code blocks
bash run/03_cost_tables.sh           # repair costs and BS-side costs of every tile
bash run/04_calibration.sh           # depth s on the first images
bash run/05_cost_estimator.sh        # cost estimator
bash run/06_table1.sh                # Table I, Figs. 3 to 5, lower part of Table IV
bash run/07_link.sh                  # row IMP, Fig. 6(a), Fig. 7, Table III (N = 48), upper part of Table IV
bash run/08_fading_importance.sh     # frequency-selective fading, importance measures
bash run/09_sizes.sh                 # Table III (N = 24, 96; T = 4, 8, 12)
bash run/10_rule.sh                  # rule (17) against rule (16)
bash run/11_long_codeword.sh         # baseline LC
bash run/12_timing_visual.sh         # Table V, Fig. 8, occlusion importance check
bash run/13_analysis.sh              # numbers and figures of the rerun
```

Every simulation saves its output after each point and skips the points already in the file, so an interrupted step resumes where it stopped. All random numbers have fixed seeds (slot model and depth calibration 20261106, evaluation 20261107, CBG retransmission 20261108, link-level runs 20261109). The block error rates are Monte Carlo estimates: the stored curve of the 368-bit code was drawn after curves of other code lengths with the same generator, so a rerun of `run/02_block_error_rates.sh` gives statistically equal rather than identical operating points. The generative repair runs in half precision, so the damages of a rerun agree with the stored ones up to small differences per frame, and the loads and gains up to the last printed digit; on a V100 the mean damage of every rerun point of Table I agrees with the stored one to within 3e-5. To rerun a single experiment with the stored block error rates and cost tables, copy `paper_results/link`, `paper_results/costs` and `paper_results/calibration` into `$OUT` and run the corresponding script.

## License

MIT, see `LICENSE`. The files in `third_party/` keep their own MIT licenses.
