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
# command line, fingerprints, json, name of the processor
import argparse, hashlib, json, platform
# file paths
from pathlib import Path
# arrays
import numpy as np
# the model and the data generators
from mesh_core import *

# folder of this file
HERE = Path(__file__).resolve().parent
# FUNCTION code: short fingerprint of an array; equal arrays give equal fingerprints
code = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
# word vectors
z = np.load(HERE / "words_data.npz")
# standard training: k = 1, 2, 3
GROW = [(1, 40), (2, 40), (3, 40)]
# name -> (samples, model options, training)
CASES = {"tree, k=1,2,3": (tree_patterns()[0], dict(), GROW),
         # same data, k = 3 only
         "tree, fixed k=3": (tree_patterns()[0], dict(), [(3, 120)]),
         # unrelated classes, small learning rate
         "flat classes, k=3": (flat_classes(5, 0.2)[0], dict(NH=1000, eta=0.01), [(3, 60)]),
         # unrelated classes, k = 1
         "flat classes, k=1": (flat_classes(10, 0.35)[0], dict(NH=1000), [(1, 60)]),
         # word codes
         "words, k=1,2,3": (word_codes(z["vec"]), dict(), GROW),
         # candidate "input-mean" (all cases above use the default "learn-mean")
         "tree, input-mean": (tree_patterns((5, 5, 12))[0], dict(NH=1000, rule="input-mean"), GROW),
         # candidate "balance"
         "tree, balance": (tree_patterns((5, 5, 12))[0], dict(NH=1000, rule="balance"), GROW)}

# options
p = argparse.ArgumentParser(); p.add_argument("--literal", action="store_true"); p.add_argument("--write", action="store_true"); a = p.parse_args()
# stored reference (empty when a new one is written); new results; overall verdict
ref = {} if a.write else json.loads((HERE / "reference.json").read_text()); new, ok = {}, True


# FUNCTION say: print one check and remember whether anything failed
def say(good, text):
    # ok is shared with the main program
    global ok
    # one failure makes the whole run fail
    ok &= bool(good); print(f"  {'ok  ' if good else 'FAIL'} {text}", flush=True)


# versions, in case results differ
print("numpy", np.__version__, platform.machine())
# go through all cases
for name, (S, par, sched) in CASES.items():
    # new model; check 1: attractors
    print(name); m = MeshCluster(**par); r = min(m.check_attractors(k) for k in (1, 2, 3)); say(r > 0.98, f"attractors recovered: {r:.3f}")
    # two rounds per k, because the literal rule is slow
    short = [(k, 2) for k, _ in sched]
    # short comparison, and the full training with --literal
    for label, sc in [("first rounds", short)] + ([("full training", sched)] if a.literal else []):
        # check 2: the same training with the fast and the literal rule
        f, l = MeshCluster(**par).fit(S, sc), MeshCluster(**par).fit(S, sc, fast=False); k = sc[-1][0]
        # fraction of samples with equal labels; largest weight difference
        same = (f.assign(S, k) == l.assign(S, k)).all(axis=1).mean(); d = max(np.abs(f.Wps - l.Wps).max(), np.abs(f.Wsp - l.Wsp).max())
        # both must agree
        say(same == 1 and d < 1e-4, f"fast = literal, {label}: same labels {same:.4f}, largest weight difference {d:.0e}")
    # full training; labels at k = 1, 2, 3
    m.fit(S, sched); g = {k: m.assign(S, k) for k in (1, 2, 3)}
    # fingerprints of data and labels, and the length of five decoded patterns
    new[name] = dict(data=code(S.astype(np.int8)), labels={str(k): code(v.astype(np.int8)) for k, v in g.items()}, decoded=np.linalg.norm(m.decode(g[3]), axis=1)[:5].tolist())
    # only if a reference exists
    if ref:
        # check 3: same data and same labels as on the reference computer
        q = ref[name]; say(q["data"] == new[name]["data"], "data same as reference"); say(q["labels"] == new[name]["labels"], "active labels same as reference (read at k = 1, 2, 3)")
        # decoded patterns may differ by rounding only
        d = np.abs(np.array(q["decoded"]) - new[name]["decoded"]).max(); say(d < 1e-4, f"decoded patterns same as reference (difference {d:.0e})")
# store the new reference
if a.write: (HERE / "reference.json").write_text(json.dumps(new, indent=1))
# verdict; exit code 0 = consistent, 1 = not
print("ALL CONSISTENT" if ok else "NOT CONSISTENT"); raise SystemExit(not ok)
