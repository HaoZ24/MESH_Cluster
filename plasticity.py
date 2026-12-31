"""Which plasticity rule of the encoder gives exact memory at large k and prototypes at k = 1 in ONE network?

Same scaffold, same decoder rule and same rule for every label in all cases. No class information, no labels set apart.
  x = s - mean(s), g = the k labels chosen by the encoder, h = sgn(W_pg g)
  decoder (always)       W_sp += eta (x - W_sp h / N_H) h^T
  encoder "none"         no change: random starting weights
  encoder "error"        W_ps += a h (x - W_sp h / N_H)^T          rule used so far: a = eta
  encoder "hebb"         W_ps += eta h x^T
  encoder "predict"      W_ps += (a / N_s) (h - W_ps x) x^T        every hidden unit learns to predict its own state from the input
k may alternate between rounds, e.g. 1 and 8. With "decay" the encoder rate is a = eta / t, t = number of the present cycle.
The MESH paper (random given states, both directions by PSEUDOINVERSE) is the reference for the best capacity.

    python plasticity.py check
    python plasticity.py rules                                 # comparison of the rules, about 15 minutes
    python plasticity.py scaling --mnist path/to/MNIST/raw     # number of patterns and of hidden units, about 2 hours with 2 processes
    python plasticity.py figure --mnist path/to/MNIST/raw      # figures 27 to 29
"""
# command line, files, two processes at a time
import argparse, json, os
from concurrent.futures import ProcessPoolExecutor
# arrays
import numpy as np
# the model, checks and data
from mesh_core import MeshCluster, rank_corr, unit
from verify import HERE, check, load_mnist
from memory_prototype import exemplars

# name -> encoder rule, values of k in turn, encoder rate falls or not, factor of the encoder rate (784 = N_s: rule used so far)
RULES = {"error, k = 8 (rule used so far)": ("error", (8,), False, 784), "Hebbian, k = 8": ("hebb", (8,), False, 1), "no encoder learning, k = 1, 8": ("none", (1, 8), False, 1),
         "error, k = 1, 8, small rate": ("error", (1, 8), False, 1), "predict, k = 8": ("predict", (8,), False, 1), "predict, k = 8, falling rate": ("predict", (8,), True, 1),
         "predict, k = 1, 8": ("predict", (1, 8), False, 1), "predict, k = 1, 8, falling rate": ("predict", (1, 8), True, 1)}
# the rule that is studied further
BEST = "predict, k = 1, 8, falling rate"


# FUNCTION train: one network; cycles = number of times that every value of k is used
def train(S, rule, ks, decay, gain, seed, NH=2000, NL=30, cycles=100, eta=.1, block=250, moving=None):
    # network, attractor check for every k in use, input relative to its mean
    m = MeshCluster(NH=NH, NL=NL, seed=seed, rule="input-mean"); check(m, max(ks)); m.s_mean = S.mean(0); X = S - m.s_mean; Ns = X.shape[1]; old = {}
    for r in range(cycles * len(ks)):
        # value of k and encoder rate of this round; all labels are chosen first and stay fixed in the round
        k = ks[r % len(ks)]; a = eta * gain / (1 + r // len(ks) if decay else 1); g = m.assign(S, k); G = m.g_to_h(g); order = m.order.permutation(len(S))
        # part of the patterns whose state changed since the last round with this k
        if moving is not None: moving.append((k, float((g != old.get(k, 1 - g)).any(1).mean()))); old[k] = g
        for b in range(0, len(S), block):
            # a block; every pattern sees the changes made by the earlier ones (triangular system, exact)
            i = order[b:b + block]; h = G[i].astype(float); x = X[i]; e = np.linalg.solve(np.eye(len(i)) + eta * np.tril(h @ h.T / NH, -1), x - h @ m.Wsp.T / NH)
            # decoder, always the error rule
            m.Wsp += eta * (e.T @ h)
            # encoder
            if rule == "error": m.Wps += a / Ns * (h.T @ e)
            if rule == "hebb": m.Wps += a * (h.T @ x)
            if rule == "predict": d = np.linalg.solve(np.eye(len(i)) + a * np.tril(x @ x.T / Ns, -1), h - x @ m.Wps.T); m.Wps += a / Ns * (d.T @ x)
    # trained network
    return m


# FUNCTION paper: model of the MESH paper; different random k-hot states, both directions by pseudoinverse
def paper(S, k, seed, NH=2000, NL=30):
    # N different states
    m = MeshCluster(NH=NH, NL=NL, seed=seed, rule="input-mean"); check(m, k); m.s_mean = S.mean(0); X = S - m.s_mean; rng = np.random.default_rng(1000 + seed); L = []; seen = set()
    while len(L) < len(S):
        t = tuple(sorted(rng.permutation(NL)[:k].tolist()))
        if t not in seen: seen.add(t); L.append(t)
    # weights; the given states are kept for the recall that starts from the state
    g = np.zeros((len(S), NL), np.float32); np.put_along_axis(g, np.array(L), 1, 1); H = m.g_to_h(g).astype(float); m.Wps = H.T @ np.linalg.pinv(X.T, rcond=1e-6); m.Wsp = NH * X.T @ np.linalg.pinv(H.T, rcond=1e-6); m.given = g; return m


# FUNCTION measure: K = large k; P, y = prototypes and groups (None for random patterns); new = patterns that were not stored
def measure(m, S, K, P=None, y=None, new=None, noise=(0, .02, .05, .1)):
    # decoded features as -1/+1; part of the features that differ
    rng = np.random.default_rng(5); sign = lambda d: np.where(d + m.s_mean >= 0, 1, -1); wrong = lambda A, B: float((A != B).mean()); g = m.assign(S, K)
    # memory at large k from exact and from noisy cues; number of different states
    out = dict(N=len(S), states=len(np.unique(g, axis=0)) / len(S), memory={str(f): wrong(sign(m.decode(m.assign(S * np.where(rng.random(S.shape) < f, -1, 1), K))), S) for f in noise})
    # similarity: rank correlation between the overlap of the hidden states and the similarity (cosine) of the patterns, random pairs
    H = m.g_to_h(g).astype(float); i, j = rng.integers(0, len(S), (2, 200000)); i, j = i[i != j], j[i != j]; U = unit(S - m.s_mean); over = np.concatenate([(H[i[b:b + 20000]] * H[j[b:b + 20000]]).mean(1) for b in range(0, len(i), 20000)]); out["similarity"] = rank_corr(over, (U[i] * U[j]).sum(1))
    # patterns that share their state with another one: which part of these pairs belongs to the same group?
    _, t = np.unique(g, axis=0, return_inverse=True); t = t.ravel(); out["alone"] = float((np.bincount(t)[t] == 1).mean())
    if y is not None: a, b = np.triu_indices(len(S), 1) if len(S) <= 6000 else (i, j); same = t[a] == t[b]; group = y[a] == y[b]; out.update(merged_pairs=int(same.sum()), merged_same_group=float(group[same].mean()) if same.any() else None, overlap_same_group=float(over[y[i] == y[j]].mean()), overlap_other_group=float(over[y[i] != y[j]].mean()))
    # same states with the best decoder (slightly regularized PSEUDOINVERSE): what the choice of the states allows
    G = H @ H.T / m.NH; out["memory_best_decoder"] = wrong(sign(G @ np.linalg.solve(G + 1e-3 * np.eye(len(S)), S - m.s_mean)), S)
    # recall that starts from the given state instead of the pattern (MESH paper only)
    if hasattr(m, "given"): out["memory_from_state"] = wrong(sign(m.decode(m.given)), S)
    # prototype at every k, stored and new patterns
    if P is not None: out["prototype"] = {str(k): wrong(sign(m.decode(m.assign(S, k))), P[y]) for k in range(1, K + 1)}; out["prototype_new"] = {str(k): wrong(sign(m.decode(m.assign(new, k))), P[y]) for k in range(1, K + 1)}
    return out


# FUNCTION job: one network for one line of the results; written so that it can run in its own process
def job(a):
    # data: versions of 10 prototypes, independent random patterns, or digits (path of the MNIST files after "mnist:")
    name, data, N, NH, seed, cycles = a; P = new = y = None; rng = np.random.default_rng(700 + seed)
    if data == "groups": P, S, new, y = exemplars(N // 10, seed)
    elif data == "random": S = rng.choice([-1., 1.], (N, 784))
    else: S = load_mnist(data[6:])[0]; S = S[rng.permutation(len(S))[:N]].astype(float); data = "mnist"
    # training and measures
    moving = []; m = paper(S, 8, seed, NH) if name == "MESH paper" else train(S, *RULES[name], seed, NH=NH, cycles=cycles, moving=moving); return dict(name=name, data=data, NH=NH, seed=seed, moving=moving[-2:], **measure(m, S, 8, P, y, new))


# FUNCTION many: a list of jobs, two at a time; every finished line is printed and saved
def many(jobs, file):
    # large jobs first
    R = []
    with ProcessPoolExecutor(2) as pool:
        for r in pool.map(job, sorted(jobs, key=lambda a: -a[2] * a[3])): R.append(r); print(r["name"].ljust(34), r["data"], "NH", r["NH"], "N", r["N"], "seed", r["seed"], "similarity", round(r["similarity"], 2), "same group", r.get("merged_same_group"), "states", round(r["states"], 2), "memory", {q: round(v, 3) for q, v in r["memory"].items()}, "best decoder", round(r["memory_best_decoder"], 3), "from state", round(r.get("memory_from_state", -1), 3), "prototype", [round(r["prototype"][q], 3) for q in ("1", "2", "3", "8")] if "prototype" in r else "", "moving", [round(q[1], 2) for q in r["moving"]], flush=True); file.write_text(json.dumps(R))


# FUNCTION capacity: largest number of patterns with at most 5% wrong features, interpolated on a logarithmic axis; None if never reached inside the measured range
def capacity(N, e, limit=.05):
    for a, b, u, v in zip(N, N[1:], e, e[1:]):
        if u <= limit < v: return float(np.exp(np.log(a) + (limit - u) / (v - u) * np.log(b / a)))
    return None


# FUNCTION curves: mean over seeds for one method, one kind of data, one N_H
def curves(R, name, data, NH, f):
    v = [r for r in R if (r["name"], r["data"], r["NH"]) == (name, data, NH)]; N = sorted({r["N"] for r in v}); return np.array(N), np.array([np.mean([f(r) for r in v if r["N"] == n]) for n in N])


# FUNCTION figure_scaling: figure 28
def figure_scaling(R):
    # one color per method, one symbol per N_H
    import make_figures as F
    fig, ax = F.plt.subplots(2, 3, figsize=(17, 10), layout="constrained"); ax = ax.flat; O, M, E, Z = BEST, "MESH paper", "error, k = 8 (rule used so far)", "no encoder learning, k = 1, 8"; mark = {1500: "v", 2000: "o", 4000: "s"}; mem = lambda r: r["memory"]["0"]; blue, black, red, gray = "#1f5fa8", "#222222", "#c0392b", "#8a8a8a"
    # a, b: error at k = 8
    for a, d, t in ((ax[0], "groups", "a  Memory, versions of 10 prototypes (k = 8)"), (ax[1], "random", "b  Memory, random patterns (k = 8)")):
        for NH, k in mark.items():
            for n, c, l in ((O, blue, "ours"), (M, black, "MESH paper")): x, v = curves(R, n, d, NH, mem); a.plot(x / NH, v, color=c, marker=k, label=f"{l}, N_H = {NH}")
        x, v = curves(R, O, d, 2000, lambda r: r["memory_best_decoder"]); a.plot(x / 2000, v, color=blue, ls=":", marker="o", mfc="w", label="ours, best decoder for the same states"); x, v = curves(R, M, d, 2000, lambda r: r["memory_from_state"]); a.plot(x / 2000, v, color=black, ls=":", marker="o", mfc="w", label="MESH paper, recall from the given state")
        if d == "groups": x, v = curves(R, E, d, 2000, mem); a.plot(x / 2000, v, color=red, marker="o", label="rule used so far"); a.axhline(.15, color="#999999", lw=1, ls="--")
        a.axvline(1, color="#dddddd", lw=1, zorder=0); a.set(title=t, xscale="log", xlabel="stored patterns / N_H", ylabel="features that differ from the stored pattern", ylim=(-.02, .92), yticks=np.arange(0, .51, .1)); a.legend(fontsize=8, loc="upper left", ncols=2, handlelength=3)
    # c: prototype
    for n, c, l in ((O, blue, "ours"), (E, red, "rule used so far"), (M, black, "MESH paper")):
        for k, st in (("1", "-"), ("8", "--")): x, v = curves(R, n, "groups", 2000, lambda r: r["prototype"][k]); ax[2].plot(x, v, color=c, ls=st, marker="o", label=f"{l}, read at k = {k}")
    ax[2].axhline(.15, color="#999999", lw=1, ls="--"); ax[2].set(title="c  Prototype", xscale="log", xlabel="stored patterns, N_H = 2,000", ylabel="features that differ from the prototype", ylim=(-.02, .72), yticks=np.arange(0, .51, .1)); ax[2].legend(fontsize=8, ncols=2, handlelength=4)
    # d: states
    for NH, k in mark.items(): x, v = curves(R, O, "groups", NH, lambda r: 1 - r["alone"]); ax[3].plot(x / NH, v, color=blue, marker=k, label=f"share a state, N_H = {NH}")
    v = [r for r in R if r["name"] == O and r["data"] == "groups" and r["merged_pairs"]]; ax[3].plot([r["N"] / r["NH"] for r in v], [r["merged_same_group"] for r in v], "x", color="#2f8f6b", label="pairs with the same state that belong to the same group"); ax[3].axhline(.1, color="#2f8f6b", lw=1, ls=":"); ax[3].set(title="d  Which patterns merge?", xscale="log", xlabel="stored patterns / N_H", ylabel="part of the patterns or pairs", ylim=(-.03, 1.05)); ax[3].legend(fontsize=8, loc="center left")
    # e: capacity
    for n, c, l in ((O, blue, "ours"), (M, black, "MESH paper")):
        for d, st in (("groups", "-"), ("random", "--")): v = [(NH, capacity(*curves(R, n, d, NH, mem))) for NH in mark]; v = [q for q in v if q[1]]; ax[4].plot(*zip(*v), color=c, ls=st, marker="o", label=f"{l}, {d}") if v else None
    ax[4].plot([1500, 4000], [1500, 4000], color="#bbbbbb", lw=1, label="N = N_H"); ax[4].axhline(784, color="#bbbbbb", lw=1, ls=":"); ax[4].text(4000, 784, "N_s", va="bottom", ha="right", fontsize=9); ax[4].set(title="e  Patterns stored with at most 5% error", xscale="log", yscale="log", xlabel="N_H", ylabel="number of patterns", xticks=list(mark), xticklabels=list(mark)); ax[4].set(ylim=(700, 9000), yticks=[1000, 2000, 4000], yticklabels=[1000, 2000, 4000]); ax[4].minorticks_off(); ax[4].legend(fontsize=8, handlelength=4)
    # f: similarity
    for n, c, l in ((O, blue, "ours"), (Z, gray, "no encoder learning"), (E, red, "rule used so far"), (M, black, "MESH paper")): x, v = curves(R, n, "mnist", 2000, lambda r: r["similarity"]); ax[5].plot(x, v, color=c, marker="o", label=l)
    ax[5].axhline(0, color="k", lw=.6); ax[5].set(title="f  Hidden states reflect similarity, MNIST (k = 8)", xscale="log", xlabel="stored patterns, N_H = 2,000", ylabel="rank correlation", ylim=(-.05, 1)); ax[5].legend(fontsize=8)
    for a in (ax[2], ax[5]): a.set(xticks=[200, 500, 1000, 2000, 6000], xticklabels=[200, 500, 1000, 2000, 6000]); a.minorticks_off()
    F.save(fig, "fig28_scaling", "Figure 28. How many patterns can be stored, and what happens beyond? Ours: predict rule, k = 1 and 8 in turn, falling encoder rate, 60 cycles. MESH paper: random given states, pseudoinverse. 30 labels, 784 features. (a) Patterns are versions (15% of the features flipped) of 10 prototypes that are never shown. x: number of stored patterns divided by the number of hidden units; y: features of the pattern read at k = 8 that differ from the stored pattern; the cue is the exact pattern. Dotted: the same states with a decoder computed by pseudoinverse; for the MESH paper, recall that starts from the given state. Dashed gray: 15%, the distance between a pattern and its prototype. (b) The same for independent random patterns. (c) y: features that differ from the prototype. (d) Blue: part of the patterns whose state at k = 8 is shared with another pattern; green: among pairs of patterns with the same state, part that belongs to the same group; dotted: chance. (e) x: N_H; y: number of patterns at which the error of (a, b) passes 5%, interpolated. (f) y: rank correlation between the overlap of the hidden states and the similarity of the images, 200,000 pairs. 2 seeds; rule used so far and no encoder learning: 1 seed."); return F


# FUNCTION figure_rules: figure 27
def figure_rules(R):
    # memory against prototype, one symbol per rule
    import make_figures as F
    C = {"error, k = 8 (rule used so far)": ("#c0392b", "o"), "Hebbian, k = 8": ("#d9772b", "v"), "no encoder learning, k = 1, 8": ("#8a8a8a", "D"), "error, k = 1, 8, small rate": ("#c9a227", "^"), "predict, k = 8": ("#7fb0dd", "s"), "predict, k = 8, falling rate": ("#7a5195", "P"), "predict, k = 1, 8": ("#2f8f6b", "X"), BEST: ("#1f5fa8", "*"), "MESH paper": ("#222222", "h")}
    fig, ax = F.plt.subplots(1, 3, figsize=(17, 6), layout="constrained")
    for a, N, t in ((ax[0], 300, "a  300 patterns"), (ax[1], 1000, "b  1,000 patterns")):
        for n, (c, k) in C.items(): v = [r for r in R if r["name"] == n and r["N"] == N]; a.plot([r["memory"]["0"] for r in v], [r["prototype"]["1"] for r in v], ls="none", marker=k, color=c, ms=15 if k == "*" else 8, label=n)
        a.axvline(.15, color="#bbbbbb", lw=1, ls="--"); a.set(title=t, xlabel="k = 8: features that differ from the stored pattern", ylabel="k = 1: features that differ from the prototype", xlim=(-.01, .2), ylim=(-.02, .5))
    # noisy cues
    for n, (c, k) in C.items(): v = [r for r in R if r["name"] == n and r["N"] == 1000]; q = list(v[0]["memory"]); ax[2].plot([100 * float(x) for x in q], [np.mean([r["memory"][x] for r in v]) for x in q], color=c, marker=k, ms=12 if k == "*" else 7)
    ax[2].plot([0, 10], [0, .1], color="#bbbbbb", lw=1, ls=":"); ax[2].axhline(.15, color="#bbbbbb", lw=1, ls="--"); ax[2].set(title="c  1,000 patterns, noisy cue, k = 8", xlabel="flipped features of the cue (%)", ylabel="features that differ from the stored pattern"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=5, fontsize=10)
    F.save(fig, "fig27_rules", "Figure 27. Which plasticity rule gives exact memory and prototypes in one network? Patterns are versions (15% of the features flipped) of 10 prototypes that are never shown; N_H = 2,000, 30 labels; same scaffold, same decoder rule; one symbol per seed. (a, b) x: features of the pattern read at k = 8 that differ from the stored pattern (exact cue); y: features of the pattern read at k = 1 that differ from the prototype. The goal is the lower left corner. Dashed: 15%, the distance between a pattern and its prototype. (c) x: part of the features of the cue that is flipped; y: as x in (a). Dotted: error of the cue itself. Mean of 3 seeds."); return F


# FUNCTION figure_images: figure 29, similarity matrices and digits
def figure_images(path):
    # versions of prototypes and digits, sorted by group or digit; ours and MESH paper
    import make_figures as F
    from shared_features import picture
    P, S, _, y = exemplars(30, 0); D = load_mnist(path)[0].astype(float); t = np.fromfile(f"{path}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int); i = np.random.default_rng(1).permutation(len(D))[:1000]; i = i[np.argsort(t[i], kind="stable")]; sets = (("groups", S, y, slice(None)), ("MNIST", D[i], t[i], slice(None, None, 3)))
    fig = F.plt.figure(figsize=(18, 16), layout="constrained"); top, low = fig.subfigures(2, 1, height_ratios=(.82, 1)); ax = top.subplots(2, 5); keep = {}
    for r, (name, X, c, s) in enumerate(sets):
        # sample x sample matrices: input, hidden states at k = 8 and k = 1, MESH paper
        m = train(X, *RULES[BEST], 0); p = paper(X, 8, 0); keep[name] = m, p; U = unit(X - m.s_mean)[s]; over = lambda q, k: (lambda H: H @ H.T / 2000)(q.g_to_h(q.assign(X, k))[s].astype(float)); V = lambda k: (lambda d: d @ d.T)(unit(m.decode(m.assign(X, k)))[s])
        for a, G, l in zip(ax[r], (U @ U.T, over(m, 8), over(m, 1), V(1), over(p, 8)), ("input patterns (cosine)", "ours, hidden, k = 8", "ours, hidden, k = 1", "ours, decoded, k = 1", "MESH paper, hidden, k = 8")): im = a.imshow(G, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest"); a.set(title=f"{'abcdefghij'[5 * r + list(ax[r]).index(a)]}  {name}: {l}", xticks=[], yticks=[]); a.title.set_fontsize(9)
    top.colorbar(im, ax=ax, shrink=.6, label="overlap or cosine"); m, p = keep["MNIST"]; X, c = sets[1][1], sets[1][2]; pick = [np.where(c == d)[0][j] for d in range(10) for j in (3, 40)]; rows = [("stored image", X[pick] - m.s_mean)] + [(f"ours, k = {k}", m.decode(m.assign(X[pick], k))) for k in (8, 5, 3, 2, 1)] + [(f"MESH, k = {k}", p.decode(p.assign(X[pick], k))) for k in (8, 1)]; b = low.subplots(len(rows), len(pick))
    for q, (l, Z) in zip(b, rows): [picture(a, z, 28) for a, z in zip(q, Z)]; q[0].set_ylabel(l, fontsize=8, rotation=0, ha="right", va="center")
    low.suptitle("k  Decoded MNIST images, two per digit", x=.02, ha="left", fontsize=11); F.save(fig, "fig29_similarity_images", "Figure 29. Similarity of the hidden states, and what is read at different k. (a to e) 300 versions of 10 prototypes, 30 per prototype, sorted by prototype; (f to j) 1,000 MNIST images sorted by digit, every third shown. x and y: patterns. Input: cosine between the patterns relative to their mean. Hidden: overlap of the hidden states h.h' / N_H. Decoded: cosine between the decoded patterns. (k) Upper row: stored images relative to the mean image. Below: patterns decoded from the labels that the image itself activates, read with different k. Red = more ink than the mean image, blue = less; every picture scaled to its own maximum. Ours: predict rule, k = 1 and 8 in turn, falling encoder rate, 100 cycles. N_H = 2,000, 30 labels, one seed. Digits are used only for sorting."); return F


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("check", "rules", "scaling", "figure")); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); o = p.parse_args()
    if o.what == "check":
        # block form against one pattern after the other
        P, S, new, y = exemplars(6, 0); a = train(S, *RULES[BEST], 0, NH=2000, cycles=3, block=25); m = MeshCluster(NH=2000, NL=30, seed=0, rule="input-mean"); m.s_mean = S.mean(0); X = S - m.s_mean
        for r in range(6):
            G = m.g_to_h(m.assign(S, (1, 8)[r % 2])).astype(float); rate = .1 / (1 + r // 2)
            for i in m.order.permutation(60): e = X[i] - m.Wsp @ G[i] / 2000; d = G[i] - m.Wps @ X[i]; m.Wsp += .1 * np.outer(e, G[i]); m.Wps += rate / 784 * np.outer(d, X[i])
        print("predict: largest difference of encoder and decoder weights:", np.abs(a.Wps - m.Wps).max(), np.abs(a.Wsp - m.Wsp).max())
        # rule used so far against the training function of the model
        a = train(S, *RULES["error, k = 8 (rule used so far)"], 0, cycles=5); m = MeshCluster(NH=2000, NL=30, seed=0, rule="input-mean").fit(S, [(8, 5)]); print("error rule against mesh_core:", np.abs(a.Wps - m.Wps).max())
        # recovery of the k-hot states for the sizes in use
        print("attractors, k = 1 to 8:", {NH: min(MeshCluster(NH=NH, NL=30, seed=s).check_attractors(k) for k in range(1, 9) for s in range(2)) for NH in (1500, 2000, 4000)})
    if o.what == "rules": many([(n, "groups", N, 2000, s, 100) for n in [*RULES, "MESH paper"] for N in (300, 1000) for s in range(3)], HERE / "results/plasticity_rules.json")
    if o.what == "scaling":
        # number of patterns relative to N_H; the largest network only up to N = N_H
        sizes = [(NH, int(round(f * NH / 10)) * 10) for NH, F in ((1500, (.1, .25, .5, 1, 2, 3)), (2000, (.1, .25, .5, 1, 2, 3)), (4000, (.1, .25, .5, 1))) for f in F]
        many([(n, d, N, NH, s, 60) for n in (BEST, "MESH paper") for d in ("groups", "random") for NH, N in sizes for s in range(2)] + [(n, "mnist:" + o.mnist, N, NH, s, 60) for n in (BEST, "MESH paper") for NH, N in sizes if NH == 2000 for s in range(2)] + [(n, d, N, NH, 0, 60) for n in ("error, k = 8 (rule used so far)", "no encoder learning, k = 1, 8") for d in ("groups", "mnist:" + o.mnist) for NH, N in sizes if NH == 2000], HERE / "results/plasticity_scaling.json")
    if o.what == "figure":
        # three figures, captions kept with the others
        figure_rules(json.loads((HERE / "results/plasticity_rules.json").read_text())); figure_scaling(json.loads((HERE / "results/plasticity_scaling.json").read_text())); F = figure_images(o.mnist)
        g = HERE / "figures/captions.json"; g.write_text(json.dumps({**json.loads(g.read_text()), **F.CAP}, indent=1, ensure_ascii=False))
