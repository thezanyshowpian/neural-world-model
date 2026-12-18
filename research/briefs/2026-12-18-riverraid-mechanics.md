# Brief: What is known about Atari 2600 River Raid mechanics for a scripted ALE policy?
Date: 2026-12-18 · Requested by: Orchestrator · Scout model: Haiku

## Answer
In ALE, fuel is RAM[55] (0x37, i.e. CPU 0xB7 minus 0x80), player x is RAM[51], and the fuel needle is a yellow pixel column in the HUD at rows ~179-188. Both RAM bytes were checked locally. The env id is `ALE/Riverraid-v5` (lowercase "r"); `ALE/RiverRaid-v5` does not exist in ale-py 0.12.1. No published scripted ALE baseline was found; the only scripted River Raid bot is a standalone reimplementation (TASVideos).

## Key details
- Env: `ALE/Riverraid-v5`, Discrete(18), RGB (210,160,3), 128-byte RAM. Actions: 3=RIGHT, 4=LEFT, 1=FIRE, 2=UP, 5=DOWN (verified locally).
- Fuel (RAM[55], verified): starts at 255, drains about 1 unit every ~3 agent steps (~0.35/step, frameskip 4). Refuel shows as upward jumps (+23, +37, +132 seen once in 614 random steps). Drain rate vs speed not tested.
- Fuel gauge HUD (verified): yellow needle, col 99-100 at full, col 93-94 at fuel 202; Pearson r=0.989 vs RAM[55] over 150 frames. Gauge box spans roughly cols 65-104, rows 175-190. Empty position and the mapping are not verified.
- Player x (RAM[51], verified): RIGHT x20 gave +14, LEFT x20 gave -15.
- RAM[56] toggles bit 7 only, so it is probably not fuel; RAM[50]/[117] (missile, per AtariARI) did not change on one FIRE test (inconclusive).
- Points: tanker 30, helicopter 60, fuel depot 80, jet 100, bridge 500. Jet is lost on bank/enemy collision, not on depots.
- Gotcha: river-raid-disasm addresses (e.g. 5F66) are the ZX Spectrum version, not Atari. Do not use them.
- Bridge: a bridge ends each level. The "48 bridges" figure is unverified.

## Sources
- AtariARI annotation, RiverRaid: player_x=51, fuel_meter_high=55, fuel_meter_low=56 (fetched; summarised): https://github.com/mila-iqia/atari-representation-learning/blob/master/atariari/benchmark/ram_annotations.py
- Stella cracking blog, fuel at RAM 0xB7 and `dec` at code 0x64C: https://overshifted.com/2021/08/28/cracking-river-raid.html
- ALE environment doc (scoring, fuel, action count, env defaults): https://ale.farama.org/environments/riverraid/
- ZX Spectrum disassembly (wrong platform): https://river-raid.github.io/river-raid-disasm/
- TASVideos standalone bot (Lord_Tom): https://tasvideos.org/4648S
- OCAtari paper (no-fuel and exploding-fuel variants): https://arxiv.org/pdf/2306.08649
- Manual text on fuel and refuelling (search snippet only, not fetched): https://discmaster.textfiles.com/view/1886/1000gamemanuals.iso/Atari%202600/River%20Raid.txt
- Local scratch: /Users/mdadnankhalid/Documents/Competitions/Winter Projects/neural-world-model/project/scratch/scout-riverraid/ (probe_ram.py, probe_needle.py, ram_trace.npy)

## Confidence
Med-high for RAM[51]/RAM[55] and the needle (local tests plus two external sources). Not verified: fuel drain vs speed, refuel amount per depot, empty-needle column, bridge/level structure and repeat cycle, missile RAM bytes, and a published scripted baseline score.
