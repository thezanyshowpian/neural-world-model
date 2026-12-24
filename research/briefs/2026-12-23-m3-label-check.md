# Brief: do RAM labels line up with the pixels (native 210x160 and 64x64, all stages)?
Date: 2026-12-23

## Answer
Player x agrees in every stage (mean abs error 0.5-2.8 native px). Car x agrees with pixels within about 20 px ahead: a blob within 6 px of the RAM centre in 90-100% of cars at 0-20 px, and 24-68% at 20-40 px, both far above a null control (about 0%). Beyond 40 px the car x labels do not beat chance in day and snow (40-80 px: real match 23% and 12%, null 19% and 21%), and are only slightly above chance in dusk, night and fog. So: player x agrees in all stages; car x agrees near and disagrees far. At 64x64 the agreement is weaker, and fog and night are worst.

## Key details
- Replay check: both val episodes (v4 s9005, hybrid s2000028) reproduce all 3329 stored 64x64 frames; RAM speed and player-x bytes match every step. Both contain all 5 stages.
- Finder (per car, row band y-2..y+12): strict blobs (diff > 60, run >= 3 native px; at 64x64 >= 1 row) plus taillight pixels (R-G > 60); road-line colour and the player sprite are removed first. Classes vs the RAM centre x+4: MATCH (within 6 px), OFFSET (within 40 px), FAR, ABSENT. Null control: same finder at x+30 and x-30.
- Native, every 10th frame, match / offset / absent (far class not shown; null match in brackets):

| px ahead | day | snow | dusk | night | fog |
|---|---|---|---|---|---|
| 0-20 | .90/.10/0 (0.0) | .95/.05/0 (0.0) | .92/.08/0 (0.0) | .94/.06/0 (0.0) | 1.0/0/0 (0.0) |
| 20-40 | .50/.50/0 (0.0) | .65/.36/0 (0.02) | .24/.76/0 (0.0) | .68/.32/0 (0.0) | .65/.29/.06 (0.0) |
| 40-80 | .23/.63/.06 (.19) | .12/.72/.05 (.21) | .19/.72/0 (.11) | .31/.65/.01 (.22) | .06/.29/.65 (.03) |
| 80-120 | .27/.24/.06 (.08) | .16/.16/0 (.05) | .11/.67/0 (0) | .08/.54/.06 (.18) | 0/0/1.0 (0) |

- 64x64, same finder: match at 0-20 px is .92 (day), .95 (snow), .88 (dusk), .42 (night), 0 (fog, absent .44); at 20-40 px .37 / .58 / .14 / .22 / 0 (fog absent 1.0); at 40+ px the absent rate is 0.8-1.0 for all stages except day 40-80 (.92 absent).
- Signed car x median at 0-20 px (native): day +3.5, snow +1.5, dusk +2.5, night +0.5, fog +0.5. Within about 4 px, so no large systematic bias near the player.
- Player x: mean abs error 2.2 (day), 0.9 (snow), 2.8 (dusk), 1.7 (night), 0.5 (fog) native px; signed +1.2, +0.4, 0.0, -1.1, +0.1.
- (c) 1 px at 64x64 = 2.5 native px horizontally (160/64) and 3.28 vertically (210/64). The 6-px native match tolerance is 2.4 px at 64x64.
- Script: internal notes · results: internal notes · log: internal notes

## Overlays (internal notes/, 25 files, 5 per stage incl. a 0-car frame)
Box colour (v3 finder): green = match, yellow = offset, orange = far, red = absent. Red line = RAM player x, blue line = sprite.
- v4_..._t0890_snow_c4: green match box on a small blue car; yellow offset boxes beside other blue cars; red absent boxes on empty snow. Checked.
- hybrid_..._t1800_night_c3: green match box on a real taillight pair near the player; red and yellow far boxes on dark road. Checked.
- Not individually checked (named by track, episode, t, stage, car count): the other 23 files.

## Risks for a CNN state reader
- Car x labels beyond about 40 px are not verifiable from pixels (chance level in day and snow). Train on near cars only, or derive car x from pixels.
- Fog cars are absent for 47% of car-frames at native and for 100% at 64x64 beyond 40 px. At 64x64 night cars at 0-20 px are absent 25% of the time.
- The 40-px search window and the road-line mask are heuristics; road-edge lines may still leak into candidates.

## Confidence
Medium. Replay and player-x checks are high confidence. Near-car match rates (0-40 px) are well above the null control. Not verified: exact car sprite size and x anchor (centre or left), and whether the night stacked boxes are duplicate slots.

## Sources
- Repo only: src/data/policies/scripted/adnan/perception.py (cars_from_ram, player_x, PLAYER_Y 143, road_edges, bit-16 note), src/data/format.py (resize_frame: PIL BILINEAR), src/data/record.py (make_env, ale_ram, RAM_SPEED 22, RAM_PLAYER_X 46), data/splits/m1_final.json (val split). No web sources used.
