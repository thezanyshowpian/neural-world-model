# Adnan explorer half (M1-3)

Three play styles that record the "explorer" data for Enduro (the expert drivers stay in `src/data/policies/`):

| kind | what it does | share of steps |
|---|---|---|
| `anchored` | follows the scripted expert most of the time, with random key bursts (eps 0.10-0.45) | 56 % |
| `crawler` | random held keys with a speed cap (vcap 14-40), so it mostly drives slowly | 35 % |
| `wanderer` | random held keys, with a stall rule (stall_n 40) | 9 % |

Files: `anchored.py`, `styles.py` (`Held`, used by crawler and wanderer), `balance.py` (per-episode and track-level key-balance controller, deficit first), `run.py` (recording driver), `__init__.py` (`make_policy(kind, key_bias)`).

Record (what produced `data/adnan/explorer_v1/`, 66 episodes, 4.07 h, seeds 600000-600065, frameskip 4, 3328 steps each):

    python -m src.data.policies.explorer.adnan.run --out data/adnan/explorer_v1 --counts 37,23,6 --seed0 600000 --bias-strength 2 --workers 8 --wave 4

(counts are per kind in the order anchored, crawler, wanderer; flags as in `run.py`; the exact final invocation is not stored, so treat this as the equivalent command.)

Measured (internal notes): every key 8.1-22.3 % (combined with Yuvraj's half 8.2-19.4 %), all 5 stages in every episode, 0 duplicate episodes, replay mismatches 0. Required rare-situation targets (standing still, road edge, steering with no car near) pass on the combined explorer; being passed, crashes and fast braking are below the expert (reported only).

Keys-matter gate: accepted as a measured null (K=24, 3 seeds, resolution about 0.15 dB). The data stays in the M1 blend for coverage; the real effect test is an M2 with/without-explorer comparison scored by M3.

Tests: `tests/data/explorer_adnan/` (hermetic, no ALE needed). Situations are measured with Yuvraj's `explorer/yuvraj/situations.py`, imported unedited.
