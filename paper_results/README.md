# Stored results

The result files behind the paper, in the layout that the scripts of `run/` write into `$OUT`. Keys of the simulation
files are `<setting>|<scheme>|<load>|<quantity>`: the setting is an operating point (`awgn_0.1`, `awgn_0.01`) in the
Table I files and a configuration name in the other files (`tokyield/names.py`, `CONFIGS`), the load is 0 for the
zero-load floor of a layout, and the quantity is a damage (`dino`, `lpips`) of shape (slots, draws, users) or a count of
preempted (`n_kill`), retransmitted (`n_retx`) or sacrificial preempted (`n_kill_sac`) blocks. `need` holds the URLLC
demands of every slot, draw, load and mini-slot, `<cfg>|meta` the parameters of a configuration and
`<cfg>|<scheme>|header` the bitmap share h of a TokYield variant.

| Path | Content | Written by |
| --- | --- | --- |
| `table1/inv2.npz`, `table1/coco.npz` | Table I draws: 400 ImageNetV2 (second images) and 400 COCO frames, 100 slots x 2 draws x 4 users, both operating points, all schemes of Table I except IMP and LC, DINOv2 and LPIPS damages | `run/06_table1.sh` |
| `table1/third.npz` | TokYield with the exact costs, the estimated costs, the position prior, the nearest-neighbor copying costs and the occlusion importance on the third ImageNetV2 images (p0 = 10 %) | `run/06_table1.sh` |
| `table1/coco_est.npz` | TokYield with the estimated costs on COCO, with the content-agnostic schemes of the same draws | `run/06_table1.sh` |
| `table1/imp_inv2.npz`, `table1/imp_coco.npz` | IMP and RND in their own draws (row IMP) | `run/07_link.sh` |
| `link/e2.npz`, `link/e4.npz`, `link/e5.npz`, `link/e6.npz` | Block error rates 0.3 to 30 %, numbers of users and packet sizes, heterogeneous receivers, ablations of Table IV | `run/07_link.sh` |
| `fading/e3f_bf0.1.npz`, `fading/e3f_bf0.03.npz` | Frequency-selective fading with TokYield-CSI | `run/08_fading_importance.sh` |
| `fading/e6sim.npz` | Puncturing by occlusion importance, attention rollout and integrated gradients, and TokYield with these measures as costs | `run/08_fading_importance.sh` |
| `sizes/e7.npz`, `sizes/tables_n24.npz`, `sizes/tables_n96.npz` | Code blocks of 6 and 24 tokens, slots of 4, 8 and 12 mini-slots, and the cost tables of the smaller and larger tiles | `run/09_sizes.sh` |
| `rule/e2_inv2.npz`, `rule/e2_coco.npz` | Rules (16) and (17) in the draws of Table I | `run/10_rule.sh` |
| `lc/lc_bler.json`, `lc/lc_fail.npz` | Block error rates of the long codewords against the erased fraction; damages of lost codewords | `run/11_long_codeword.sh` |
| `calibration/` | `depth_choice.json` (s = 3, index order, h), the candidates s = 1, 2, 3 in both orders and the reference curves on the first images | `run/04_calibration.sh` |
| `costs/tables_*.npz` | Repair costs (`t_dino`, `t_lpips`), BS-side costs (`t_clip`), interleaved-block costs (`k_*`) and nearest-neighbor copying costs (`tnn_*`) of the 400 frames of each set | `run/03_cost_tables.sh` |
| `costs/first_images/` | The same for the 1000 first ImageNetV2 images, even rows (calibration) and odd rows | `run/03_cost_tables.sh` |
| `costs/estimator_*.npz`, `costs/estimator_*.json` | Scores of the cost estimator for the third ImageNetV2 images and COCO, the position prior, the chosen model | `run/05_cost_estimator.sh` |
| `costs/importance_costs.npz` | Occlusion importance, integrated gradients and attention rollout per tile of the second images | `run/08_fading_importance.sh` |
| `link/bler_points.json`, `link/bler_punctured.json` | Block error rate of the code blocks over Es/N0 with the operating points; block error rate of punctured blocks | `run/02_block_error_rates.sh` |
| `timing/timing.json` | Table V times (V100) | `run/12_timing_visual.sh` |
| `validation/importance_check.json` | Occlusion importance against the BS-side cost on 200 first images | `run/12_timing_visual.sh` |
| `visual/` | Fig. 8: frame 51 of the second images at the load of 16 % and p0 = 10 % | `run/12_timing_visual.sh` |
| `images/` | File lists of the second and third ImageNetV2 images | |
| `derived/` | `analysis.json`, `additivity.json`, `retx_select.json`, `lc_load.json`: the loads, gains, intervals and other derived quantities that `paper_tools/` prints | `run/paper.sh --recompute` |
