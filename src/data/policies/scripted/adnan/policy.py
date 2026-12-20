"""AdnanExpert: scripted Enduro expert. ITERATION 3 = FINAL (defaults xm=0, night_brake=1.15; README.md next to this file). Logic of iteration 2 + iteration flag; iter-1 data is not reproducible with this version. v2 (spec: project/proposals/2026-12-20-scripted-expert.md, USER DECISIONS
D3 rules, D4 knobs, D5 mistakes, D6 governor). Perception: perception.py.

Defaults the spec left open (all documented here):
- Threat car speed: constant V_CAR = 30 (no per-car speed is observable); boxed-in braking stops at v <= V_CAR + 2
  (and never brakes at v <= 8, so the crawl cannot inflate the brake share).
- Rows ahead d = 143 - y_i; a car is a threat for -3 < d < L and |dx| < G (G*0.6 while "overconfident").
- Road geometry: the road is NOT fixed on screen (curves move it; steering to |px-85| ~ 13 already hit the road line
  in curves, which slows the car), so the road lines at row 144 are read from the frame every step
  (perception.road_edges: first/last pixel differing from the ground colour; default 46..129 on straight road).
  Road-edge margin MARGIN = 9 px from px to a line. x_pref = road centre + B*(half width - MARGIN) (B in +-0.8).
- Lateral window: G_eff = G + W0 (W0 = 10 px: car bodies are 8-14 px wide, G<=10 would collide for sure); targets
  |dx| >= G_eff + 4 (spec: G+8) to pass a car; overconfidence shrinks G by 40%.
- Free side: moving to p = dx_threat -/+ (G+8) puts the player at least G from every other car with d < L, and
  keeps px inside [left+MARGIN, right-MARGIN].
- Follow (rule 4) vs overtake (rule 3): per encounter (continuous threat presence) follow with probability 1-A, but
  follow lasts at most FOLLOW_MAX = 40 steps, then overtake.
- Overtake start d < L*(0.5+0.5A); boxed-in / follow braking starts at d < L*(0.5+0.5s) (late-brake mistake).
- Edge guard: px within MARGIN-2 of a road line -> steer inward (priority 2, after crash recovery).
- Lane keeping trigger |err| > 4; steer H steps (stop early on sign flip); never steers toward a
  car within the side window (-8 < d < L, |dx| < G+8).
- Speed control (rule 6) with hysteresis brake mode: brake when v > V*+3+M until v <= V*+1.
- Time-to-collision brake: while side-stepping, brake (5/6) when (d-3)/(0.2*(v-V_CAR)) < lateral_needed/1.6 steps.
- Quota push (rule 7): passes counted from RAM byte 49 (cars-to-pass counter, decrements per pass; found by
  correlation with +1 rewards); expected 200*t/3328, behind by > 10 -> V* += 8 (cap 62).
- Knob drift: every 10 steps an Ornstein-Uhlenbeck step around the drawn value (correlation ~300 steps), clipped to the
  personality range +-10% of its width (or FULL range when no personality) and through knobs.clip_knobs.
- Mistakes (D5): delay k=round((1-s)*6) steps on the perceived state; Gaussian noise (1-s)*6 px on dx (x1.5 night/fog);
  miss a car p=(1-s)*0.08 per car-step (x2 night/fog); overconfidence p=(1-s)*0.05 per new encounter.
- Governor (D6): rolling window 3328 own actions, active after 300 steps; share < 6% biases among EQUIVALENT actions:
  FIRE vs NOOP in the speed band, 7/8 vs 2/3 when steering, 4 vs 5/6 when braking (only when the steer is optional),
  harmless "wander" steers in cruise, deliberate speed overshoot (brake cycles) when 4/5/6 are under-represented.
ITERATION 2 (ticket p1-010; probe: project/scratch/m1-2/probe/report.md). All thresholds are relative to G_eff:
- G_eff = max(G + W0, CONTACT + 2): real contact is |dx| < CONTACT = 18 px (blob x) and d < DC = 12 rows (not d-3).
- Time to contact ttc = (d - DC) / closing, closing = max(observed mean decrease of the nearest threat's d over 3 steps,
  prior 0.185 v - 4.7, 1.0). Brake (v > 8) when ttc < 6 in ANY branch (emergency), in boxed/follow regardless of v (iter 1
  needed v > 32), and in an overtake when ttc < lateral_needed/1.6 + 2.
- Block margin: no steer toward a car with -12 < d < L and |dx| < BLK = max(G_eff + 4, CONTACT + BLOCK_MARGIN) (+10 at
  dusk/night/fog in "auto"); alongside cars (d down to -12) count for steering block, free-side checks and overtake continuation.
  RAM dx of LEFT cars is corrected by +3.5 px (RAM overstates their distance).
- perception "auto" (default): blob (pixel) x in day/snow for cars with d < L and |dx_ram| < G_eff + 10, RAM x elsewhere; at
  dusk/night/fog RAM x with an extra XM = 10 px margin on the threat and block tests. "ram" / "pixel" keep working.
- night_brake=True: at dusk/night/fog L x 1.3 and braking triggered 2 rows earlier.
- F1: outside recovery/threat engagement FIRE whenever v < V* - 3 (D duty only within 3 below V*); recovery keeps FIRE.
- Governor: brakes 4/5/6 trigger at share < 3.4 % (hard floor 3 %), the other actions at < 6 %. Brake share comes ONLY from isolated
  1-step taps (no threat, no recovery, no brake mode, v >= 20 or v <= 8; 4 when straight, 5/6 when steering that way or the side is
  free), always followed by FIRE. Braking at v <= 8 is free (probe: 63/63 cases delta 0), so taps there are cost-free; safety brakes
  still never fire at v <= 8. The +4 overshoot only when a brake deficit is on and v >= 0.9 V* and v >= 20; cruise brake cycle gate v >= 20.
- epsilon: class attribute `epsilon` = 0.0, hard cap 0.05, counted in describe()["random_steps"].
ITERATION 3 (ticket p1-011): constructor flags `iteration` (3), `xm`, `night_brake`, `side_choice`. Explicit arg wins; None resolves
from ITER_DEFAULTS[iteration] (edit that dict to change defaults). `xm` (px) is the dim-stage margin of the auto-perception
threat/block tests; `night_brake` is bool or float: True -> L multiplier 1.3, False/0/<=1.0 -> off, float m > 1 -> multiplier m
(self.night_brake stays a bool = "brake 2 rows earlier", self.night_mult is the multiplier). `side_choice` (p1-012): overtake only on the side away from the threat (|ndx| >= 4), else hold/brake.
iteration=2 reproduces the stored v3 data (xm 10, night_brake True). ITERATION 3 IS FINAL: defaults xm=0, night_brake=1.15 (L x1.15 at dim stages), ot_margin=-6, side_choice off, existing tuned_ranges.json (no re-tune); recorded as data/adnan/scripted_v4.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from src.data.policies.scripted.adnan import knobs as K
from src.data.policies.scripted.adnan import perception as P

V_CAR = 30.0
W0 = 10.0     # sum of half car widths (px): player ~7 + other car ~3..7; knob G is the clearance BEYOND it
MARGIN = 9.0  # px between the player centre and a road line (half car width + 2)
CONTACT = 18.0       # px: |dx| (blob) below which a car touches the player (p95 of crash culprits, probe)
BLOCK_MARGIN = 8.0   # px added to CONTACT for the steering block
DC = 12.0            # rows: contact distance (culprit d at crash ~ 13-15, closing 2 rows/step)
LEFT_BIAS = 3.5      # px added to RAM dx of cars on the left (RAM overstates their distance)
XM = 10.0            # px extra margin on the RAM-x threat/block tests at dusk/night/fog (legacy name; default of ITER_DEFAULTS)
NIGHT_MULT = 1.3     # L multiplier for night_brake=True
ITER_DEFAULTS = {2: dict(xm=10.0, night_brake=True), 3: dict(xm=0.0, night_brake=1.15)}   # iteration 3 = FINAL (user decision 2026-12-20)
TTC_BRAKE = 6.0
BACK = -12           # cars alongside / just passed still block steering down to d = -12
BRAKE_TRIGGER = 0.034
PIX_MAXDEV = 99.0    # px: blobs further than this from the RAM x are ignored (outliers: other cars / road lines)
FOLLOW_MAX = 40
WINDOW = 3328
SHARE_MIN = 0.06
EPS_CAP = 0.05
# (steer, longitudinal) -> action ; steer -1 left, 0, +1 right ; long 0 none, 1 fire, 2 brake
_ACT = {(0, 0): 0, (0, 1): 1, (0, 2): 4, (1, 0): 2, (1, 1): 7, (1, 2): 5, (-1, 0): 3, (-1, 1): 8, (-1, 2): 6}
_KN = K.KNOB_NAMES


class AdnanExpert:
    """name = "adnan_expert"; needs_ram = True (record.py puts info["ram"] = uint8[128] into info).

    AdnanExpert(personality=None, knobs=None, ranges=None, perception="ram", governor=True)
    reset(seed) draws personality + knobs (deterministic per seed) and clears all state;
    act(obs, info) -> int in 0..8; describe() -> {"personality", "knobs", "perception", "random_steps"}.
    """
    name = "adnan_expert"
    needs_ram = True
    epsilon = 0.0

    def __init__(self, personality=None, knobs=None, ranges=None, perception="auto", governor=True, night_brake=None,
                 ot_margin=-6.0, ttc_emergency=2.0, steer_noop_v=0.0, iteration=3, xm=None, side_choice=False):
        if iteration not in ITER_DEFAULTS:
            raise ValueError(f"unknown iteration {iteration!r}; known: {sorted(ITER_DEFAULTS)}")
        dflt = ITER_DEFAULTS[iteration]
        self.iteration = iteration
        self.xm = float(dflt["xm"] if xm is None else xm)
        if self.xm < 0:
            raise ValueError("xm must be >= 0")
        nb = dflt["night_brake"] if night_brake is None else night_brake
        if isinstance(nb, (bool, np.bool_)) and nb:
            mult = NIGHT_MULT
        elif isinstance(nb, (bool, np.bool_)) or nb is None:
            mult = 1.0
        else:
            mult = float(nb)
            if mult < 0:
                raise ValueError("night_brake multiplier must be >= 0")
        self.night_mult = mult if mult > 1.0 else 1.0
        self.side_choice = bool(side_choice)
        if perception not in ("auto", "ram", "pixel"):
            raise ValueError("perception must be 'auto', 'ram' or 'pixel'")
        self.night_brake = self.night_mult > 1.0
        self.ot_margin, self.ttc_em, self.steer_noop_v = float(ot_margin), float(ttc_emergency), float(steer_noop_v)
        if personality is not None and personality not in K.PERSONALITIES:
            raise ValueError(f"unknown personality {personality!r}")
        self._p_arg, self._k_arg, self._r_arg = personality, knobs, ranges
        self.perception, self.governor = perception, governor
        self.reset(0)

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int = 0) -> None:
        self.seed = int(seed)
        ranges = self._r_arg or K.load_ranges()
        self.personality = self._p_arg or K.personality_for_seed(self.seed)
        if self._k_arg is not None:
            k0 = K.clip_knobs(self._k_arg)
        else:
            k0 = K.draw_knobs(self.personality, self.seed, ranges)
        self.knobs0 = {n: (int(k0[n]) if n in K.INT_KNOBS else float(k0[n])) for n in _KN}
        self.kn = dict(self.knobs0)
        rg = ranges.get(self.personality, K.FULL_RANGES) if (self._k_arg is None or self._p_arg) else K.FULL_RANGES
        lo, hi = [], []
        for n in _KN:
            a, b = rg.get(n, K.FULL_RANGES[n])
            if n == "B":
                a, b = abs(a), abs(b)
                a, b = min(a, b), max(a, b)
            w = b - a
            lo.append(min(a - 0.1 * w, abs(self.knobs0[n]) if n == "B" else self.knobs0[n]))
            hi.append(max(b + 0.1 * w, abs(self.knobs0[n]) if n == "B" else self.knobs0[n]))
        self._lo, self._hi = np.array(lo), np.array(hi)
        self._sign_b = -1.0 if self.knobs0["B"] < 0 else 1.0
        self._mag0 = np.array([abs(self.knobs0[n]) if n == "B" else self.knobs0[n] for n in _KN], float)
        self._mag = self._mag0.copy()
        self.rng = np.random.default_rng([self.seed, 3])
        self.t = 0
        self.hist = deque(maxlen=8)
        self.prev_v = None
        self.prev_cnt = None
        self.prev_nd = None
        self.cl_hist = deque(maxlen=3)
        self.tap_next = False
        self.last_brake_t = -10
        self._dim = False
        self.passes = 0
        self.edges = P.DEFAULT_EDGES
        self.recover = 0
        self.ot_dir, self.ot_hold = 0, 0
        self.lk_dir, self.lk_hold = 0, 0
        self.brake_mode = False
        self.brake_floor = 0.0
        self.encounter = False
        self.follow_left = 0
        self.follow_mode = False
        self.overconf = False
        self.random_steps = 0
        self.win = deque()
        self.counts = np.zeros(9, int)

    def describe(self) -> dict:
        return {"personality": self.personality,
                "knobs": {n: (int(self.knobs0[n]) if n in K.INT_KNOBS else float(self.knobs0[n])) for n in _KN},
                "perception": self.perception, "random_steps": int(self.random_steps),
                "iteration": self.iteration, "night_brake": self.night_brake,
                "xm": self.xm, "night_mult": self.night_mult, "side_choice": self.side_choice}

    # ------------------------------------------------------------------ helpers
    def _drift(self):
        a = 1 - 10 / 300
        z = self.rng.standard_normal(len(_KN))
        w = (self._hi - self._lo)
        self._mag = np.clip(self._mag0 + a * (self._mag - self._mag0) + 0.3 * np.sqrt(1 - a * a) * w * z,
                            self._lo, self._hi)
        d = {n: float(self._mag[i]) for i, n in enumerate(_KN)}
        d["B"] *= self._sign_b
        self.kn = K.clip_knobs(d)

    def _closing(self, v):
        obs = float(np.mean(self.cl_hist)) if self.cl_hist else 0.0
        return max(obs, 0.185 * v - 4.7, 1.0)

    def _ttc(self, d, v):
        dc = DC + (2.0 if (self.night_brake and self._dim) else 0.0)
        return (d - dc) / self._closing(v)

    def _need_brake(self, v, d, dx, G):
        """Side-step cannot finish before contact: ttc < lateral_needed / 1.6 px per step + 2 (never at v <= 8)."""
        if v <= 8:
            return False
        need = max(0.0, CONTACT + 4 - abs(dx)) / 1.6  # lateral travel until the car is clear of CONTACT (+4 px slack)
        return self._ttc(d, v) < need + self.ot_margin

    def _xpref(self, kn):
        l, r = self.edges
        return 0.5 * (l + r) + kn["B"] * (0.5 * (r - l) - MARGIN)

    def _deficit(self):
        n = len(self.win)
        if not self.governor or n < 300:
            return None
        trig = np.full(9, SHARE_MIN)
        trig[4:7] = BRAKE_TRIGGER
        return self.counts < trig * n

    def _side_free(self, p, cars, L, G, px):
        if not (self.edges[0] + MARGIN <= px + p <= self.edges[1] - MARGIN):
            return -1.0
        best = 1e9
        for d, dx, _ in cars:
            if BACK < d < L:
                best = min(best, abs(dx - p))
        return best if best >= G else -1.0

    # ------------------------------------------------------------------ act
    def act(self, obs: np.ndarray, info: dict) -> int:
        kn = self.kn
        r = info["ram"]
        v = int(r[22])
        if self.t % 10 == 0:
            self._drift()
            kn = self.kn
        self.t += 1
        s = kn["s"]
        # --- crash detection (current state, undelayed) and pass counting
        if self.prev_v is not None and self.prev_v - v >= 15:
            self.recover = kn["R"]
        self.prev_v = v
        cnt = int(r[49])
        if self.prev_cnt is not None and 1 <= self.prev_cnt - cnt <= 3:
            self.passes += self.prev_cnt - cnt
        self.prev_cnt = cnt
        stage = P.stage_of(obs)
        bad = stage in ("night", "fog")
        self._dim = bad or stage == "dusk/dawn"
        px = P.player_x(r)
        self.edges = P.road_edges(obs, self.edges)
        L = kn["L"] * (self.night_mult if self._dim else 1.0)
        G = max(kn["G"] + W0, CONTACT + 2.0)
        use_pix = self.perception == "pixel" or (self.perception == "auto" and not self._dim)
        # --- perceived state, delayed by k steps
        raw = []
        for i, y, xl in P.cars_from_ram(r):
            xc = xl + 4.0
            dx = xc - px
            d = P.PLAYER_Y - y
            if use_pix and (self.perception == "pixel" or (d < L and abs(dx) < G + 10)):
                xp = P.pixel_car_x(obs, y, xc)
                if xp != xc and abs(xp - xc) <= PIX_MAXDEV:  # blob found; a miss/outlier falls through to the RAM correction
                    raw.append((d, xp - px))
                    continue
            if dx < 0:
                dx += LEFT_BIAS
            raw.append((d, dx))
        self.hist.append((v, px, raw))
        k = int(round((1 - s) * 6))
        pv, ppx, praw = self.hist[max(-len(self.hist), -1 - k)]
        sig = (1 - s) * 6 * (1.5 if bad else 1.0)
        pmiss = (1 - s) * 0.08 * (2.0 if bad else 1.0)
        cars = []
        for d, dx in praw:
            if pmiss > 0 and self.rng.random() < pmiss:
                continue
            cars.append((d, dx + (self.rng.normal(0, sig) if sig > 0 else 0.0), 0))
        # use own current v for speed control, delayed px for geometry
        rc = 0.5 * (self.edges[0] + self.edges[1])
        centre_err = px - rc

        act = self._decide(v, ppx, cars, kn, bad, L, G, centre_err, s)
        # --- epsilon random steps (default off, hard cap)
        eps = min(self.epsilon, EPS_CAP)
        if eps > 0 and self.rng.random() < eps:
            act = int(self.rng.integers(9))
            self.random_steps += 1
        self.win.append(act)
        self.counts[act] += 1
        if act in (4, 5, 6):
            self.last_brake_t = self.t
        if len(self.win) > WINDOW:
            self.counts[self.win.popleft()] -= 1
        return int(act)

    def _decide(self, v, px, cars, kn, bad, L, G, centre_err, s):
        defi = self._deficit()
        xm = self.xm if (self.perception == "auto" and self._dim) else 0.0
        BLK = max(G + 4, CONTACT + BLOCK_MARGIN) + xm
        # ---- rule 1: crash recovery (steer to centre, FIRE kept: no rule depends on it having an effect during the lock)
        if self.recover > 0:
            self.recover -= 1
            self.ot_dir = self.lk_dir = 0
            self.brake_mode = False
            self.tap_next = False
            st = 0 if abs(centre_err) < 3 else (-1 if centre_err > 0 else 1)
            return _ACT[(st, 1)]
        # edge guard
        if px < self.edges[0] + MARGIN - 2 or px > self.edges[1] - MARGIN + 2:
            self.ot_dir = self.lk_dir = 0
            return _ACT[(-1 if centre_err > 0 else 1, 1 if v < 20 else 0)]
        # ---- speed target (rules 6, 7)
        Vs = kn["C"] * (kn["W"] if bad else 1.0)
        expect = 200 * self.t / 3328
        if self.passes < expect - 10:
            Vs += 8
        Vs = min(Vs, 62.0)
        # ---- threats
        Geff = max(G - (0.4 * kn["G"] if self.overconf else 0.0), CONTACT + 2.0)
        thr = [(d, dx) for d, dx, _ in cars if -3 < d < L and abs(dx) < Geff + xm]
        if thr:
            if not self.encounter:
                self.encounter = True
                self.overconf = self.rng.random() < (1 - s) * 0.05
                self.follow_mode = self.rng.random() > kn["A"]
                self.follow_left = FOLLOW_MAX
            nd, ndx = min(thr)
            if self.prev_nd is not None and 0 < self.prev_nd - nd < 15:
                self.cl_hist.append(self.prev_nd - nd)
            ttc = self._ttc(nd, v)
        else:
            self.encounter = False
            self.overconf = False
            self.cl_hist.clear()
            ttc = 1e9
        Lb = L * (0.5 + 0.5 * s)
        Lo = L * (0.5 + 0.5 * kn["A"])
        steer, lng, safety, hold = 0, 0, False, False
        handled = False
        if thr:
            # free sides relative to the nearest threat
            others = [c for c in cars if c[0] > BACK]
            pl = ndx - (G + 4)
            pr = ndx + (G + 4)
            fl = self._side_free(pl, others, L, G, px)
            fr = self._side_free(pr, others, L, G, px)
            if fl < 0 and fr < 0:
                # ---- rule 2: boxed in
                self.ot_dir = 0
                safety = True
                handled = True
                if v > 8 and (ttc < TTC_BRAKE or (nd < Lb and v > V_CAR + 2)):
                    lng = 2
                    if abs(ndx) >= 4:
                        steer = -1 if ndx > 0 else 1
                    if not (self.edges[0] + MARGIN + 4 <= px + 4 * steer <= self.edges[1] - MARGIN - 4):
                        steer = 0
                else:
                    lng = 0
                    hold = True
            elif self.follow_mode and self.follow_left > 0 and nd > 25:
                # ---- rule 4: follow
                self.follow_left -= 1
                handled = True
                safety = True
                self.ot_dir = 0
                lng = 2 if (v > 8 and (ttc < TTC_BRAKE or (v > V_CAR + 4 and nd < Lb))) else 0
                hold = lng == 0  # follow: never FIRE towards the car
            elif nd < Lo or self.ot_dir != 0:
                # ---- rule 3: overtake
                if self.ot_dir == 0:
                    if self.side_choice and abs(ndx) >= 4:
                        # p1-012: only overtake on the side away from the threat; if it is not free, hold like follow/brake
                        if (fl if ndx >= 4 else fr) >= 0:
                            self.ot_dir = -1 if ndx >= 4 else 1
                        else:
                            handled = True
                            safety = True
                            lng = 2 if (v > 8 and ttc < TTC_BRAKE) else 0
                            hold = lng == 0
                    elif fl < 0:
                        self.ot_dir = 1
                    elif fr < 0:
                        self.ot_dir = -1
                    else:
                        pref = self._xpref(kn) - px
                        # least lateral travel first; the lane bias only breaks near ties (+-5 px)
                        score_l = -abs(pl) + (5.0 if pref < 0 else 0.0)
                        score_r = -abs(pr) + (5.0 if pref > 0 else 0.0)
                        self.ot_dir = -1 if score_l > score_r else 1
                    if self.ot_dir != 0:
                        self.ot_hold = kn["H"]
                handled = True
                safety = True
                steer = self.ot_dir
                if self.ot_dir != 0 and self._need_brake(v, nd, ndx, G):
                    lng = 2
        if not handled:
            # not a threat engagement; continue an overtake until the car is cleared (alongside cars count down to d = -12)
            if self.ot_dir != 0:
                block = [c for c in cars if BACK < c[0] < L and abs(c[1]) < BLK]
                self.ot_hold -= 1
                if self.ot_hold > 0 or block:
                    steer = self.ot_dir
                    safety = True
                    ahead = [c for c in block if c[0] > -3]
                    if ahead:
                        nd2, ndx2 = min((c[0], c[1]) for c in ahead)
                        if self._need_brake(v, nd2, ndx2, G):
                            lng = 2
                else:
                    self.ot_dir = 0
        elif self.ot_dir != 0:
            self.ot_hold -= 1
        # ---- emergency brake: time to contact of the nearest threat < 6 steps (any branch)
        if thr:
            # the overtake branch brakes through _need_brake (it knows the lateral progress); a car already beyond
            # CONTACT + 2 laterally cannot be hit by standing still
            if v > 8 and ttc < self.ttc_em and abs(ndx) < CONTACT + 2 and self.ot_dir == 0:
                lng, safety = 2, True
            elif lng == 0 and nd < 3 * self._closing(v) + 12:
                hold = True
            self.prev_nd = nd
        else:
            self.prev_nd = None
        # ---- rule 5: lane keeping (only when no safety steer)
        if steer == 0 and not thr and self.ot_dir == 0:
            xpref = self._xpref(kn)
            err = xpref - px
            if self.lk_hold <= 0 and abs(err) > 4:
                self.lk_dir = 1 if err > 0 else -1
                self.lk_hold = kn["H"]
            if self.lk_hold > 0:
                self.lk_hold -= 1
                if self.lk_dir * err < 0:
                    self.lk_hold = 0
                else:
                    steer = self.lk_dir
            if steer:
                for d, dx, _ in cars:
                    if BACK < d < L and abs(dx) < BLK and dx * steer > 0:
                        steer = 0
                        break
        # ---- rule 6: speed control (unless a safety brake / follow already decided)
        if lng == 0:
            over = Vs + 3 + kn["M"]
            brake_def = defi is not None and defi[4:7].any()
            if brake_def and v >= 0.9 * Vs and v >= 20:
                over += 4  # F7: overshoot only with a brake deficit, near the target and at v >= 20
            if self.brake_mode:
                if v <= self.brake_floor or v <= 8:
                    self.brake_mode = False
            elif v > over and v >= 20:
                self.brake_mode, self.brake_floor = True, Vs + 1
            if self.brake_mode and not (handled and not steer and safety and thr and v <= V_CAR + 2):
                lng = 2
            elif v < Vs - 3 and not hold:
                lng = 1  # F1: always FIRE well below the target
            elif v < Vs and not hold:
                lng = 1 if self.rng.random() < kn["D"] else 0
            if handled and thr and nd < Lb and v <= V_CAR + 2 and lng == 2 and ttc >= TTC_BRAKE:
                lng = 0
        if lng == 2 and v <= 8:
            lng = 0
        # ---- governor taps: isolated 1-step brakes (free at v <= 8), always followed by FIRE
        if self.tap_next:
            self.tap_next = False
            if lng == 0:
                lng = 1
        elif (defi is not None and defi[4:7].any() and not thr and not handled and self.ot_dir == 0 and not self.brake_mode
              and lng != 2 and (v >= 20 or v <= 8) and self.t - self.last_brake_t >= 3):
            opts = []
            if defi[4] and steer == 0:
                opts.append((self.counts[4], 4))
            if defi[5] and (steer == 1 or (steer == 0 and self._side_ok(1, px, cars, L, BLK))):
                opts.append((self.counts[5], 5))
            if defi[6] and (steer == -1 or (steer == 0 and self._side_ok(-1, px, cars, L, BLK))):
                opts.append((self.counts[6], 6))
            if opts:
                a = min(opts)[1]
                self.tap_next = True
                return a
        # ---- governor: choose among equivalent actions
        if defi is not None:
            steer, lng = self._govern(v, px, cars, kn, Vs, L, G, steer, lng, safety, thr, defi, BLK)
        return _ACT[(steer, lng)]

    def _side_ok(self, dr, px, cars, L, BLK):
        if not (self.edges[0] + MARGIN + 4 <= px + dr * 6 <= self.edges[1] - MARGIN - 4):
            return False
        for d, dx, _ in cars:
            if BACK < d < L and abs(dx) < BLK and dx * dr > -2:
                if dx * dr > 0 or abs(dx) < BLK:
                    return False
        return True

    def _govern(self, v, px, cars, kn, Vs, L, G, steer, lng, safety, thr, defi, BLK):
        def side_ok(dr):
            return self._side_ok(dr, px, cars, L, BLK)
        if lng == 2:
            if steer == 0 and not thr and (defi[4] or defi[5] or defi[6]):
                opts = [(self.counts[4], 0)]
                if side_ok(1):
                    opts.append((self.counts[5], 1))
                if side_ok(-1):
                    opts.append((self.counts[6], -1))
                steer = min(opts)[1]
            elif steer != 0 and not safety and defi[4] and not (defi[5] or defi[6]):
                steer = 0
            return steer, lng
        if safety:
            # only FIRE vs none on the safety steer is free
            if steer != 0:
                want1 = defi[7 if steer > 0 else 8] and v <= Vs + 1
                want0 = defi[2 if steer > 0 else 3] and v >= min(Vs - 6, self.steer_noop_v)
                if want1 and not want0:
                    lng = 1
                elif want0 and not want1:
                    lng = 0
            return steer, lng
        if steer != 0:
            want1 = defi[7 if steer > 0 else 8] and v <= Vs + 1
            want0 = defi[2 if steer > 0 else 3] and v >= min(Vs - 6, self.steer_noop_v)
            if want1 and not want0:
                lng = 1
            elif want0 and not want1:
                lng = 0
            return steer, lng
        # cruise, no steer: FIRE vs NOOP, wander steers
        if lng == 0:
            if defi[1] and v <= Vs + 1 and not defi[0] is False:
                lng = 1
            if not thr and (defi[2] or defi[3] or defi[7] or defi[8]):
                cand = [d_ for d_, a, b in ((1, 2, 7), (-1, 3, 8)) if (defi[a] or defi[b]) and side_ok(d_)]
                if cand:
                    steer = cand[0] if len(cand) == 1 else (1 if self.rng.random() < 0.5 else -1)
                    if defi[7 if steer > 0 else 8] and v <= Vs + 1:
                        lng = 1
                    elif defi[2 if steer > 0 else 3] and v >= min(Vs - 6, self.steer_noop_v):
                        lng = 0
        return steer, lng
