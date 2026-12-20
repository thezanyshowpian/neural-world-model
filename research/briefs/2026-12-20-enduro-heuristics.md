# Brief: What driving heuristics make a strong Enduro player or scripted agent?
Date: 2026-12-20 · Requested by: Orchestrator · Scout model: Haiku

## Answer
Published guidance says avoid collisions above all (a hit stops you and several cars pass), keep to the rail where traffic is thin, dodge through the biggest gap, and slow down in fog or at night. No scripted Enduro agent or RAM map was found. Sources do not give day length in time, the collision speed loss, or the weather schedule.

## Key details
- Quota: day 1 = 200 passes, later days = 300; missing it at daybreak ends the game. [ALE page, AtariAge manual]
- Local probe (3 seeds): noop, fire, random, and steer-random all end at exactly 3328 agent steps. Fire-only passes 8 cars. Day 1 looks clock-driven, so the 200 quota is far off. Script: project/scratch/scout-heur/policy_probe.py.
- Collisions: hitting a car is "the worst thing"; speed drops to zero and ~5-6 cars pass you. If forced, hit the rail. [GameFAQs Sec. 5-6]
- Lanes: centre gives dodge room; rail side is sparse; start fast while traffic is thin. [GameFAQs Sec. 6]
- Throttle: hold FIRE to accelerate. Sources conflict on release: manual says speed is kept; FAQ says the car drifts. Pull back = brake (manual). [AtariAge manual, GameFAQs]
- Weather: fog halves visibility (slow down); night shows only taillights; ice reduces steering response. [GameFAQs, AtariAge manual]

Ranked heuristics (cars passed / reaching day 2):
1. Zero-collision steering: pick the biggest gap ahead, never hit a car.
2. Tap FIRE to hold speed; avoid full throttle in dense traffic.
3. Shift to the rail lane when dense traffic is ahead.
4. Release FIRE or brake in fog/night, not on empty road.
5. Track the on-screen quota meter; push early.
6. On ice, reduce steering inputs.

## Sources
- ALE Enduro: https://ale.farama.org/environments/enduro/
- AtariAge manual: https://atariage.com/manual_html_page.php?SoftwareLabelID=163
- GameFAQs Enduro FAQ (mirror): https://gopherproxy.meulie.net/tilde.pink/0/~bencollver/gamefaqs/text/atari2600/enduro/enduro-faqs-35485.txt
- OC_Atari (Enduro not in covered list): https://github.com/k4ntz/OC_Atari

## Confidence
Med. Verified: quota numbers; local 3328-step episodes. Not verified: day length in time, collision speed loss, fog/night schedule, RAM addresses, any scripted agent, and the 1656 DreamerV2 score (secondary source).
