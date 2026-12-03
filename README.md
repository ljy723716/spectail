# SpecTail

SpecTail speeds up flow-matching vision-language-action policies (π0, π0.5, X-VLA) without training.
It reuses the unexecuted tail of the previous action chunk as a draft, checks and refines it in one
batched action-head pass, and executes the actions that pass the check.

![SpecTail overview](assets/overview.png)

This repository contains the method, the full-generation baseline, the comparison methods used in
the paper (RTI-DP, Falcon, VLA-Rolling), the calibration of SpecTail's thresholds, and the LIBERO-Plus
and VLABench evaluation clients.

## Installation

Policy environment (π0 / π0.5):

1. Install openpi at commit `215abfb217dbac7d5f1273282331b9b1866c0479` and follow its PyTorch
   instructions (including the patched `transformers` files).
2. `pip install -e .` in this repository.

X-VLA uses its own environment (`transformers==4.51.3`, `torch`, `pillow`, `scipy`) plus
`pip install -e . --no-deps` and `openpi-client`.

Simulator environments: [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and
[VLABench](https://github.com/OpenMOSS/VLABench) as described in their repositories, plus
`openpi-client` and `pip install -e . --no-deps`. Set `VLABENCH_ROOT` to the `VLABench/VLABench`
folder.

## Checkpoints

Place (or link) the checkpoints under `checkpoints/` with the names used in `configs/`:

| name | source |
|---|---|
| `pi0_libero` | openpi `gs://openpi-assets/checkpoints/pi0_libero`, converted to PyTorch with openpi's conversion script |
| `pi05_libero` | [lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) |
| `pi0_vlabench` | VLABench release [VLABench/pi0-primitive-10task](https://huggingface.co/VLABench/pi0-primitive-10task), converted to PyTorch with openpi's conversion script |
| `pi05_vlabench` | `plainft_h30_40k` of [SeonghoonYu/RACE2_vlabench](https://huggingface.co/SeonghoonYu/RACE2_vlabench) |
| `xvla_libero` | [2toINF/X-VLA-Libero](https://huggingface.co/2toINF/X-VLA-Libero) |
| `xvla_vlabench` | [2toINF/X-VLA-VLABench](https://huggingface.co/2toINF/X-VLA-VLABench) |
| `paligemma_tokenizer.model` | `gs://big_vision/paligemma_tokenizer.model` (π0.5 LIBERO) |
| `ace/<cell>.pt` | VLA-Rolling confidence estimators, trained with `scripts/train_ace.py` |

## Evaluation

Start a policy server, then run a benchmark client in the simulator environment:

```
python scripts/serve.py --config configs/pi0_vlabench.json --method spectail
python scripts/eval_vlabench.py --model pi0 --episodes 0-49 --output outputs/pi0_vlab/spectail
```

- `--method`: `spectail`, `full_generation`, `rti_dp`, `falcon` or `vla_rolling`. Settings default to the
  config. VLA-Rolling needs a confidence estimator per config, trained with `scripts/train_ace.py`.
- LIBERO-Plus: `python scripts/eval_libero.py --model pi0 --suite libero_spatial --output ...`
- LIBERO-10 with object perturbation: `python scripts/eval_libero.py --model pi05 --suite libero_10 --states 0-49 --perturb 0.10 --output ...`
- Latency: serve with `--compile --busy-poll` on an otherwise idle GPU.
- `python scripts/summarize.py <output dir>` reports the success rate and the time per executed action.

The thresholds in `configs/` are calibrated. For a new model or benchmark, calibrate them with
`scripts/run_calibration.sh` (see the script headers of `scripts/calibrate.py` and
`scripts/select_timesteps.py`).

## Layout

```
configs/                 one file per model x benchmark: checkpoint, horizon, SpecTail settings,
                         calibrated thresholds and comparison-method settings
data/                    LIBERO-Plus task list (1000 tasks, 250 per suite); VLABench ACE episodes
src/spectail/
  method.py              SpecTail round: route, verify-refine pass, verifier, execution
  baseline.py            full generation from noise in N steps (also records calibration data)
  calibration.py         offline computation of T_k = phi * Rc_k
  rules.py               orientation checks (sensitive-phase signal)
  models/                adapters: openpi.py (π0, π0.5), xvla.py (X-VLA), policy loading
  compare/               comparison methods: RTI-DP, Falcon, VLA-Rolling
  serving/server.py      websocket policy server (openpi-client wire format)
  clients/               simulator-side observation and action conversion
  warmup.py              records every compiled graph before timing
scripts/
  serve.py               start a policy server
  eval_libero.py         LIBERO-Plus client; LIBERO-10 with object perturbation
  eval_vlabench.py       VLABench client (official Evaluator)
  calibrate.py, run_calibration.sh, select_timesteps.py
  train_ace.py           confidence-estimator training for VLA-Rolling
  summarize.py           success rate and ms per executed action
```

## Acknowledgements

Built on [openpi](https://github.com/Physical-Intelligence/openpi). The VLA-Rolling comparison uses
code from [VLA-Rolling](https://github.com/ZJU-OmniAI/VLA-Rolling) (see `NOTICE`). Apache-2.0, see `LICENSE`.
