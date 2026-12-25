"""
check_consistency.py - run this after any change to mesh_core.py, and on every new computer.

    python check_consistency.py              compare with reference.json
    python check_consistency.py --literal    also run the written sample-by-sample rule in full (about 20 minutes)
    python check_consistency.py --write      store the present results as the new reference

It checks that
  1. the k-hot states are attractors,
  2. train_round_fast gives the same labels and weights as the literal train_round,
  3. data, active labels and decoded patterns are the same as in reference.json (made on another computer).
"""
import argparse, hashlib, json, platform
from pathlib import Path
import numpy as np
from mesh_core import *

HERE = Path(__file__).resolve().parent
code = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
z = np.load(HERE / "words_data.npz")
GROW = [(1, 40), (2, 40), (3, 40)]
CASES = {"tree, k=1,2,3": (tree_patterns()[0], dict(), GROW),
         "tree, fixed k=3": (tree_patterns()[0], dict(), [(3, 120)]),
         "flat classes, k=3": (flat_classes(5, 0.2)[0], dict(NH=1000, eta=0.01), [(3, 60)]),
         "flat classes, k=1": (flat_classes(10, 0.35)[0], dict(NH=1000), [(1, 60)]),
         "words, k=1,2,3": (word_codes(z["vec"]), dict(), GROW)}

p = argparse.ArgumentParser(); p.add_argument("--literal", action="store_true"); p.add_argument("--write", action="store_true"); a = p.parse_args()
ref = {} if a.write else json.loads((HERE / "reference.json").read_text()); new, ok = {}, True


def say(good, text):
    global ok
    ok &= bool(good); print(f"  {'ok  ' if good else 'FAIL'} {text}", flush=True)


print("numpy", np.__version__, platform.machine())
for name, (S, par, sched) in CASES.items():
    print(name); m = MeshCluster(**par); r = min(m.check_attractors(k) for k in (1, 2, 3)); say(r > 0.98, f"attractors recovered: {r:.3f}")
    short = [(k, 2) for k, _ in sched]
    for label, sc in [("first rounds", short)] + ([("full training", sched)] if a.literal else []):
        f, l = MeshCluster(**par).fit(S, sc), MeshCluster(**par).fit(S, sc, fast=False); k = sc[-1][0]
        same = (f.assign(S, k) == l.assign(S, k)).all(axis=1).mean(); d = max(np.abs(f.Wps - l.Wps).max(), np.abs(f.Wsp - l.Wsp).max())
        say(same == 1 and d < 1e-4, f"fast = literal, {label}: same labels {same:.4f}, largest weight difference {d:.0e}")
    m.fit(S, sched); g = {k: m.assign(S, k) for k in (1, 2, 3)}
    new[name] = dict(data=code(S.astype(np.int8)), labels={str(k): code(v.astype(np.int8)) for k, v in g.items()}, decoded=np.linalg.norm(m.decode(g[3]), axis=1)[:5].tolist())
    if ref:
        q = ref[name]; say(q["data"] == new[name]["data"], "data same as reference"); say(q["labels"] == new[name]["labels"], "active labels same as reference (read at k = 1, 2, 3)")
        d = np.abs(np.array(q["decoded"]) - new[name]["decoded"]).max(); say(d < 1e-4, f"decoded patterns same as reference (difference {d:.0e})")
if a.write: (HERE / "reference.json").write_text(json.dumps(new, indent=1))
print("ALL CONSISTENT" if ok else "NOT CONSISTENT"); raise SystemExit(not ok)
