"""Print side-by-side tables from the three eval JSONs (random, scripted v1, scripted_v2)."""
import json, os
D = os.path.dirname(__file__)
names = ["random", "scripted", "scripted_v2"]
J = {n: json.load(open(f"{D}/riverraid_{n}.json")) for n in names}
print("| policy | bridges/ep | mean br | steps/ep | eps>=900 | score/ep |")
print("|---|---|---|---|---|---|")
for n in names:
    j = J[n]; pe = j["per_episode"]
    print(f"| {n} | {j['bridges_per_ep']} | {sum(j['bridges_per_ep'])/8:.2f} | {[e['steps'] for e in pe]} | {sum(e['steps']>=900 for e in pe)}/8 | {[int(e['score']) for e in pe]} |")
print()
print("| policy | fuel min | fuel mean | refuels/ep | frac<25% | lives lost/ep | reader MAE | ph16/ep | ph16 union | ah8/ep | ah8 union | act entropy | actions used |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n in names:
    j = J[n]
    ll = [p["lives_lost"] for p in j["fuel_per_episode"]]
    print(f"| {n} | {j['fuel_min']} | {j['fuel_mean']:.0f} | {j['refuels_per_ep']} | {j['frac_below_25pct']:.3f} | {ll} | {j['reader_mae_all']:.2f} | {j['ph16_per_ep_mean']:.0f} | {j['ph16_union']} | {j['ah8_per_ep_mean']:.0f} | {j['ah8_union']} | {j['action_entropy_norm']:.2f} | {j['actions_used']}/18 |")
print()
for n in names:
    j = J[n]
    print(n, "death causes", j["death_causes"], "| MAE by RAM bin", {k: (round(v, 2) if v is not None else None) for k, v in j["reader_mae_by_ram_bin"].items()}, "| bias", {k: (round(v, 2) if v is not None else None) for k, v in j["reader_bias_by_ram_bin"].items()})
j = J["scripted_v2"]
print("v2 deaths per episode (step, cause, bridges_so_far):")
for p in j["fuel_per_episode"]:
    print(p["seed"], [(d["step"], d["cause"], d["bridges_so_far"]) for d in p["deaths"]])
