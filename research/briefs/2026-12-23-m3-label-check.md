# Brief: do RAM labels line up with the pixels (native 210x160 and 64x64, all stages)?
Date: 2026-12-23

## Answer
Player x agrees in every stage (mean abs error 0.5-2.8 native px, about 0.2-1.1 px at 64x64). Car x does not agree beyond about 20 px ahead. Within 0-20 px, RAM cars sit on a blob in 90-100% of cases. Beyond that, the RAM x is off by 6-40 px, the direction varies by stage, and many far cars are absent (fog 40-120 px: 90-100% absent at native). So: player x agrees in all stages, car x disagrees in all stages beyond 20 px. Training on raw car x labels teaches noisy positions.

## Key details
- Replay check: both episodes (v4 s9005, hybrid s2000028) reproduce all 3329 stored frames at 64x64, and RAM speed/player-x bytes match every step. Both contain all 5 stages.
- Method: per RAM car, look at the row band y-2..y+12 (native) and find blobs that differ from the row's road colour (mode over cols 50-120). Classes: ABSENT (no blob in band), MATCH (nearest blob within 6 px of RAM centre x+4), OFFSET (blob within 40 px, off by more than 6), FAR (blob present, none within 40 px). Native and 64x64 are scored separately. 64x64 quantisation makes MATCH stricter.
- Table (every 10th frame, both episodes; n = cars; native match/offset/absent/far):

| bin px ahead | day | snow | dusk | night | fog |
|---|---|---|---|---|---|
| 0-20 | n52 .90/.10/0/0 | n20 .90/.10/0/0 | n25 .96/.04/0/0 | n84 .94/.06/0/0 | n43 1.0/0/0/0 |
| 20-40 | n54 .50/.50/0/0 | n31 .65/.35/0/0 | n21 .24/.76/0/0 | n130 .42/.35/.15/.08 | n52 .27/.33/.23/.17 |
| 40-80 | n167 .23/.62/.07/.08 | n109 .12/.71/.06/.12 | n53 .15/.76/0/.09 | n295 .09/.54/.24/.13 | n140 0/.09/.91/0 |
| 80-120 | n33 .27/.21/.06/.45 | n19 .16/.16/0/.68 | n9 .11/.67/0/.22 | n63 .08/.24/.11/.57 | n33 0/0/1.0/0 |

- Summary by stage (all bins, native): match .40 / .32 / .37 / .30 / .23 (day/snow/dusk/night/fog); absent .04 / .03 / 0 / .16 / .60.
- Signed car x error, median (native px): day +2.5, snow -7.5, dusk +5.5, night +0.5, fog -0.5. Per bin the bias changes sign, e.g. snow 40-80 -19, dusk 40-80 +14, night 80-120 +36. No single constant offset fits.
- bit 16 clear vs set (after the +22/-19 correction in perception.py): match .38 vs .30, offset .32 vs .41, absent .14 vs .20. The corrected bit-16-clear cars are not worse.
- Player-x error: mean abs native px day 2.2, snow 0.9, dusk 2.8, night 1.7, fog 0.5; signed mean +1.2, +0.4, 0.0, -1.1, +0.1.
- (c) 1 px at 64x64 = 2.5 native px horizontally (160/64), 3.28 vertically (210/64).
- Script: internal notes · results: internal notes · log: internal notes

## Overlays (internal notes/, 20 files)
Box colour: green = match, yellow = offset, orange = far, red = absent. Red line = RAM player x, blue line = sprite. Labels show distance d and class initial. Detail-viewed: v4_..._t1580_dusk_c3 (boxes 16-40 px left of a visible car), hybrid_..._t2310_fog_c4 (only faint cars), hybrid_..._t1800_night_c3 (taillight pair 25-30 px right of a far box), v4_..._t0890_snow_c4 (boxes beside small blue cars, one on a car). The other 16 are named by track, episode, t, stage and car count; not individually checked.
Note: 15 overlays are from the v4 episode and 5 from the hybrid episode (prefix hybrid_). Five overlays show 4 RAM cars.

## Risks for a CNN state reader
- Far car x labels are off by 6-40 px and the offset varies by stage, so a CNN learns to predict a biased position. Use near labels (0-40 px) only, or relabel from pixels.
- Fog is mostly absent (60% absent at native), so far fog cars cannot be learned from pixels at all.
- Night taillights and low-contrast cars can be missed by contrast gating.
- The 64x64 band search is coarse and the MATCH tolerance is about 2.4 px at 64, so 64x64 "offset" rates are inflated by quantisation.
- The OFFSET class may include other blobs (road edges, taillight pairs, horizon); this is not verified per blob.

## Confidence
Medium. Replay and player-x checks are high confidence. Car classification depends on the band, threshold 60 and nearest-blob rule. Not verified: true car sprite size and x anchor (centre or left), whether offsets are caused by the RAM formula or by a pixel-finder artifact, and whether night stacked boxes are duplicate slots.

## Sources
- Repo only: src/data/policies/scripted/adnan/perception.py (cars_from_ram, player_x, PLAYER_Y 143, bit-16 note), src/data/format.py (resize_frame: PIL BILINEAR), src/data/record.py (make_env, ale_ram, RAM_SPEED 22, RAM_PLAYER_X 46), data/splits/m1_final.json (val split). No web sources used.
