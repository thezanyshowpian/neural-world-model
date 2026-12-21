"""Adnan's scripted expert (imported unchanged) with the settings that drove best in our search."""
from src.data.policies.scripted.adnan.policy import AdnanExpert

# found by random search over the expert's knobs with skill s=1 (no deliberate mistakes), see README note
BEST = dict(s=1.0, C=60.58, L=39.4, G=8.32, A=0.94, B=0.37, H=5, D=0.71, M=4.66, W=0.89, R=2)


def best_expert(seed: int) -> AdnanExpert:
    knobs = dict(BEST)
    knobs["B"] *= 1 if seed % 2 else -1          # drive on either side of the road
    pol = AdnanExpert(personality="racer", knobs=knobs, governor=False, night_brake=False)
    pol.reset(seed)
    return pol
