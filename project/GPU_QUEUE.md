# Compute queue

## Hardware
| Device | Use | Notes |
|---|---|---|
| `kaggle-t4x2`: Kaggle notebook, 2x NVIDIA T4 (16 GB each) | Training, eval sweeps | ~30 GPU-h/week quota (shared by both GPUs); 12 h max per run, so training must checkpoint and resume; use fp16 (T4 has no fast bf16); batch jobs only |
| `mac-m4`: user's MacBook Air, Apple M4, 24 GB | Demo/player, FPS benchmarks, data recording, small debug runs | PyTorch MPS backend; this is the interactive-speed target machine |

Kaggle access: `.venv/bin/kaggle` (CLI 2.2.5, authenticated as the user; never print or copy the token).
Workflow: data up with `kaggle datasets create/version` (private) -> job with `kaggle kernels push`
(private, GPU on) -> `kaggle kernels status` -> `kaggle kernels output` into models/ and runs/.
Two small runs may share kaggle-t4x2 as one-run-per-GPU. Log GPU-hours used per run in the table below.

## GPU-hours used this week
| Week of | Run | GPU-h |
|---|---|---|

## Rule
One holder at a time per device unless stated above. Claim before launching, release when done.
Stale claims (holder finished or crashed) are released by the Orchestrator.

## Current holder
| Device | Holder (agent) | Job / run_id | Claimed at | Expected end |
|---|---|---|---|---|
| | | | | |

## Waiting
| Agent | Job | Requested at |
|---|---|---|
