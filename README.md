<div align="center">

<h1>SpecTail</h1>

<p><b>Training-Free Acceleration of Flow-Based VLA Inference<br>via Speculative Reuse of Discarded Actions</b></p>

<p>
  <img src="https://img.shields.io/badge/Paper-coming_soon-lightgrey?style=for-the-badge" alt="Paper">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=for-the-badge" alt="License"></a>
  <img src="https://img.shields.io/badge/Models-π0_|_π0.5_|_X--VLA-orange?style=for-the-badge" alt="Models">
</p>

</div>

## 🌟 Overview

A flow-based VLA policy predicts a chunk of actions but executes only the first few, then starts the
next round from pure noise. **SpecTail** reuses the discarded tail of the previous chunk as a draft. In
one batched action-head pass it checks the draft action by action and refines it, then executes the
actions that pass the check. No training is needed.

<p align="center">
  <img src="assets/overview.png" width="560" alt="Base VLA vs. SpecTail">
</p>
<p align="center"><i>Base VLA vs. SpecTail. (a) Per-round latency of the base model. (b) The base model restarts every round from noise. (c) SpecTail verifies and refines the reused tail in one pass.</i></p>

## 📊 Results

Success rate (SR, %) and speedup of per-round latency over the base model with 10 denoising steps
(A100, batch size 1, `torch.compile`). Best in each column in bold.

**LIBERO-Plus** (1,000 tasks)

| Method | π0 SR | π0 Speedup | π0.5 SR | π0.5 Speedup | X-VLA SR | X-VLA Speedup |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| Base model | 72.0 | 1.00× | 84.8 | 1.00× | 69.7 | 1.00× |
| RTI-DP | 22.7 | 1.27× | 58.4 | 1.29× | 69.7 | 1.80× |
| Falcon | 58.3 | 1.04× | 84.4 | 0.96× | 69.6 | 0.86× |
| VLA-Rolling | 61.3 | 1.00× | 82.7 | 0.96× | 70.0 | 1.28× |
| **SpecTail** | **72.3** | **1.29×** | **87.3** | **1.34×** | **71.2** | **2.41×** |

**VLABench** (10 primitive tasks × 50 episodes)

| Method | π0 SR | π0 Speedup | π0.5 SR | π0.5 Speedup | X-VLA SR | X-VLA Speedup |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| Base model | 51.2 | 1.00× | **61.9** | 1.00× | **20.0** | 1.00× |
| RTI-DP | 14.2 | **1.25×** | 3.9 | **1.34×** | 19.2 | 2.13× |
| Falcon | 27.1 | 0.99× | 22.7 | 0.88× | 18.2 | 0.95× |
| VLA-Rolling | 13.4 | 1.00× | 5.4 | 0.96× | 19.6 | 1.32× |
| **SpecTail** | **55.4** | **1.25×** | 59.7 | 1.13× | 19.4 | **2.25×** |

## 🛠 Installation

**Policy environment (π0 / π0.5)**

1. Install [openpi](https://github.com/Physical-Intelligence/openpi) at commit
   `215abfb217dbac7d5f1273282331b9b1866c0479` and follow its PyTorch instructions (including the
   patched `transformers` files).
2. Install this repository:
   ```bash
   pip install -e .
   ```

**X-VLA environment**: `transformers==4.51.3`, `torch`, `pillow`, `scipy`, `openpi-client`, then
`pip install -e . --no-deps`.

**Simulators**: install [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and
[VLABench](https://github.com/OpenMOSS/VLABench) following their repositories, then add
`openpi-client` and `pip install -e . --no-deps`. Set `VLABENCH_ROOT` to the `VLABench/VLABench` folder.

## 📦 Checkpoints

Place (or link) the checkpoints under `checkpoints/` with the names used in `configs/`.

| Name | Source |
|:--|:--|
| `pi0_libero` | openpi `gs://openpi-assets/checkpoints/pi0_libero` ¹ |
| `pi05_libero` | [lerobot/pi05_libero_finetuned_v044](https://huggingface.co/lerobot/pi05_libero_finetuned_v044) |
| `pi0_vlabench` | [VLABench/pi0-primitive-10task](https://huggingface.co/VLABench/pi0-primitive-10task) ¹ |
| `pi05_vlabench` | [SeonghoonYu/RACE2_vlabench](https://huggingface.co/SeonghoonYu/RACE2_vlabench) (`plainft_h30_40k`) |
| `xvla_libero` | [2toINF/X-VLA-Libero](https://huggingface.co/2toINF/X-VLA-Libero) |
| `xvla_vlabench` | [2toINF/X-VLA-VLABench](https://huggingface.co/2toINF/X-VLA-VLABench) |
| `paligemma_tokenizer.model` | `gs://big_vision/paligemma_tokenizer.model` (π0.5 LIBERO) |
| `ace/<config>.pt` | VLA-Rolling confidence estimators, trained with `scripts/train_ace.py` |

¹ Converted to PyTorch with openpi's conversion script.

## 🚀 Evaluation

Start a policy server, then run a benchmark client in the simulator environment:

```bash
python scripts/serve.py --config configs/pi0_vlabench.json --method spectail
python scripts/eval_vlabench.py --model pi0 --episodes 0-49 --output outputs/pi0_vlab/spectail
```

| Task | Command |
|:--|:--|
| LIBERO-Plus | `python scripts/eval_libero.py --model pi0 --suite libero_spatial --output ...` |
| LIBERO-10 with object perturbation | `python scripts/eval_libero.py --model pi05 --suite libero_10 --states 0-49 --perturb 0.10 --output ...` |
| Summary (SR, time per action) | `python scripts/summarize.py <output dir>` |

- `--method`: `spectail`, `full_generation`, `rti_dp`, `falcon` or `vla_rolling`. Settings default to the config.
- Latency: serve with `--compile --busy-poll` on an otherwise idle GPU.
- The thresholds in `configs/` are calibrated. For a new model or benchmark, run
  `scripts/run_calibration.sh` (details in the headers of `scripts/calibrate.py` and `scripts/select_timesteps.py`).

## 🗂 Repository Structure

```
configs/              one file per model × benchmark (checkpoint, SpecTail settings, thresholds, baselines)
data/                 LIBERO-Plus task list; VLABench episodes for ACE training
src/spectail/
├── method.py         SpecTail round: route, verify-refine pass, verifier, execution
├── baseline.py       full generation from noise (also records calibration data)
├── calibration.py    offline threshold calibration
├── rules.py          orientation checks (sensitive-phase signal)
├── models/           π0 / π0.5 (openpi.py) and X-VLA (xvla.py) adapters
├── compare/          comparison methods: RTI-DP, Falcon, VLA-Rolling
├── serving/          websocket policy server
├── clients/          simulator-side observation and action conversion
└── warmup.py         compiles every graph before timing
scripts/              serve, eval_libero, eval_vlabench, calibrate, train_ace, summarize
```

## 🙏 Acknowledgements

Built on [openpi](https://github.com/Physical-Intelligence/openpi). The VLA-Rolling comparison uses
code from [VLA-Rolling](https://github.com/ZJU-OmniAI/VLA-Rolling) (see `NOTICE`).
Released under the Apache-2.0 license.
