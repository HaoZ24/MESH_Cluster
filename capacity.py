"""Capacity: how many patterns can be recalled, and what happens beyond that number?

Follows the analysis of the MESH paper (Sharma, Chandra & Fiete, 2022): store N patterns, cue with each of them,
and plot the information per input bit against N. Two things differ between the paper and our clustering model,
so they are changed one at a time:

  method               state of a pattern                        weights between features and hidden units
  "pinv"               given in advance, one k-hot state each    pseudoinverse (the paper)
  "hebb"               given in advance                          Hebbian sum (the paper's comparison)
  "error"              given in advance                          our error rule, encoder and decoder
  "hebb-error"         given in advance                          encoder Hebbian, decoder with our error rule
  "input-mean",        chosen by the network from the input      our error rule (two of the candidate models)
  "balance"

For the last two, "best_" measures use the best possible decoder for the states that the network has chosen
(least squares; the limit of the error rule once the states no longer change). They separate two causes of loss:
patterns that share a state, and a decoder that has not caught up with changing states.

    python capacity.py curve  --data random      # N_L = 18, k = 3, N_H = 300 as in the paper
    python capacity.py curve  --data mnist --mnist path/to/MNIST/raw
    python capacity.py size                      # how does the capacity grow with N_H?
    python capacity.py labels --data random      # the network chooses the states: effect of k
    python capacity.py large                     # N_L = 32, k = 3, N_H = 200: up to 4,960 patterns
    python capacity.py settle                    # why does the clustering model rebuild its patterns badly for k > 1?
    python capacity.py figure --mnist path/to/MNIST/raw     # figure 14, after all of the above
"""
# command line, files
import argparse, json
# all combinations of k labels
from itertools import combinations
# file paths
from pathlib import Path
# arrays
import numpy as np
# the clustering model and the rank correlation
from mesh_core import MeshCluster, rank_corr, state_id
# reader for the MNIST files
from verify import load_mnist

# folder of this file
HERE = Path(__file__).resolve().parent


# FUNCTION info: information per bit for a fraction p of wrong bits (formula of the paper, appendix E.4)
def info(p):
    # avoid log(0)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    # 1 bit if p = 0, 0 bits if p = 1/2
    return 1 + p * np.log2(p) + (1 - p) * np.log2(1 - p)


# FUNCTION given_states: N different k-hot states in random order
def given_states(NL, k, N, rng):
    # all possible states as lists of labels
    c = np.array(list(combinations(range(NL), k)))
    # stop if there are fewer states than patterns
    assert N <= len(c), "more patterns than k-hot states"
    # N of them, as rows with k ones
    g = np.zeros((N, NL), np.float32); np.put_along_axis(g, c[rng.permutation(len(c))[:N]], 1, 1)
    # rows of 0/1
    return g


# FUNCTION error_rule_given: our error rule, but the state of every pattern is given in advance
def error_rule_given(m, X, H, rounds, block=250):
    # repeat for all rounds
    for _ in range(rounds):
        # new random order
        order = m.order.permutation(len(X))
        # blocks of patterns, solved as in MeshCluster.train_round_fast
        for a in range(0, len(X), block):
            # patterns and states of this block
            i = order[a:a + block]; h = H[i]
            # overlap with patterns learned earlier in the block
            earlier = np.tril(h @ h.T / m.NH, -1)
            # errors of all patterns of the block
            e = np.linalg.solve(np.eye(len(i)) + m.eta * earlier, X[i] - h @ m.Wsp.T / m.NH)
            # decoder and encoder learn from the same error
            m.Wsp += m.eta * (e.T @ h); m.Wps += m.eta * (h.T @ e)


# FUNCTION store: learn the patterns S with one method; returns the network and a function pattern -> hidden input
def store(method, S, NL, NH, k, seed, rounds):
    # random generator for the given states; patterns as 64-bit numbers
    rng = np.random.default_rng(1000 + seed); S = S.astype(np.float64)
    # the network chooses the states itself: exactly the clustering model
    if method in ("input-mean", "balance"):
        # training with a fixed k, all rounds but the last
        m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule=method); m.fit(S, [(k, rounds - 1)])
        # states before the last round, last round, states after it
        before = m.assign(S, k); m.train_round_fast(S, k); g = m.assign(S, k)
        # fraction of patterns that still change their state
        m.moving = float((g != before).any(1).mean())
        # network and states
        return m, g
    # states given in advance; the paper uses the patterns as they are, the other rules get them without their mean,
    # because Hebbian learning fails on data that share a large part
    m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule="none" if method == "pinv" else "input-mean"); g = given_states(NL, k, len(S), rng)
    # patterns relative to their mean; the states never change
    if method != "pinv": m.s_mean = S.mean(0); S = S - m.s_mean
    # nothing moves
    m.moving = 0.
    # hidden states of the patterns
    H = m.g_to_h(g).astype(np.float64)
    # the paper: pseudoinverse in both directions; the factor NH only cancels the 1/NH of our decoder
    if method == "pinv": m.Wps = H.T @ np.linalg.pinv(S.T); m.Wsp = S.T @ np.linalg.pinv(H.T) * NH
    # Hebbian: sum over patterns
    if method == "hebb": m.Wps = H.T @ S; m.Wsp = S.T @ H
    # our rule with given states
    if method in ("error", "hebb-error"): error_rule_given(m, S, H, rounds)
    # the same decoder with a Hebbian encoder
    if method == "hebb-error": m.Wps = H.T @ S
    # network and the given states
    return m, g


# FUNCTION recall: cue with stored patterns, return all measures
def recall(m, S, g0, k, flip, rng):
    # cue: every feature flipped with probability flip
    cue = S * np.where(rng.random(S.shape) < flip, -1, 1)
    # labels found by the network, scaffold state, decoded pattern before the sign
    g = m.assign(cue, k); h = m.g_to_h(g).astype(np.float64); x = h @ m.Wsp.T / m.NH
    # "input-mean" stores deviations from the mean input
    if m.rule == "input-mean": x = x + m.s_mean
    # fraction of wrong features for every pattern, after the sign
    p = (np.where(x >= 0, 1, -1) != S).mean(1)
    # deviations from the mean pattern, for data whose patterns share a large part
    d, t = x - S.mean(0), S - S.mean(0); cos = (d * t).sum(1) / np.maximum(np.linalg.norm(d, axis=1) * np.linalg.norm(t, axis=1), 1e-12)
    # is the decoded pattern closest to the right stored pattern?
    near = ((d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)) @ (t / np.linalg.norm(t, axis=1, keepdims=True)).T).argmax(1) == np.arange(len(S))
    # all measures
    return dict(wrong=float(p.mean()), info=float(info(p.mean())), recovered=float((p <= .01).mean()), cos=float(cos.mean()), itself=float(near.mean()),
                # part of the pattern that is reproduced before the sign, relative to the stored pattern
                overlap=float(((x * S).sum(1) / (S * S).sum(1)).mean()), right_state=float((g == g0).all(1).mean()))


# FUNCTION hopfield: classical network with symmetric Hebbian weights, for comparison (it has a cliff)
def hopfield(S, flip, rng, steps=30):
    # Hebbian weights without self-connections; start from the cue
    W = S.T @ S / S.shape[1]; np.fill_diagonal(W, 0); x = S * np.where(rng.random(S.shape) < flip, -1, 1)
    # one unit block after the other (16 blocks per step), so that the network cannot jump between two states
    for _ in range(steps):
        # random order of the units in every step
        for u in np.array_split(rng.permutation(S.shape[1]), 16): x[:, u] = np.where(x @ W[:, u] >= 0, 1, -1)
    # fraction of wrong bits
    p = (x != S).mean(1)
    # same measures as above, where they exist
    return dict(wrong=float(p.mean()), info=float(info(p.mean())), recovered=float((p <= .01).mean()))


# FUNCTION patterns: N patterns of the chosen data
def patterns(a, N, Ns, seed):
    # random independent bits, as in the paper
    if a.data == "random": return np.random.default_rng(500 + seed).choice([-1., 1.], (N, Ns))
    # MNIST training images, black/white
    return load_mnist(a.mnist)[0][np.random.default_rng(500 + seed).permutation(60000)[:N]].astype(np.float64)


# FUNCTION one: store and recall N patterns with one method
def one(a, method, N, Ns, NL, NH, k, seed, rounds):
    # patterns; generator for the noise
    S = patterns(a, N, Ns, seed); rng = np.random.default_rng(seed)
    # comparison network without scaffold
    if method == "hopfield": return dict(method=method, N=N, seed=seed, **{f"{q}_{f}": v for f in (0, 5, 10) for q, v in hopfield(S, f / 100, rng).items()})
    # learn; hidden states in use
    m, g = store(method, S, NL, NH, k, seed, rounds); H = m.g_to_h(g).astype(np.float64)
    # number of different states, and number of linearly independent ones
    r = dict(method=method, N=N, Ns=S.shape[1], NL=NL, NH=NH, k=k, seed=seed, states=int(state_id(g).max() + 1), rank=int(np.linalg.matrix_rank(H)))
    # fraction of patterns that changed their state in the last round
    r["moving"] = m.moving
    # recall with 0, 5 and 10% flipped features
    for f in (0, 5, 10): r.update({f"{q}_{f}": v for q, v in recall(m, S, g, k, f / 100, rng).items()})
    # the same with the best decoder for the present states (least squares)
    if method in ("input-mean", "balance"):
        # stored patterns of the rule, best decoder
        m.Wsp = m.target(S).T @ np.linalg.pinv(H.T) * NH
        # recall again
        for f in (0, 10): r.update({f"best_{q}_{f}": v for q, v in recall(m, S, g, k, f / 100, np.random.default_rng(seed)).items()})
    # does the hidden state reflect the similarity of the patterns? rank correlation over pairs
    i, j = rng.integers(0, N, (2, 100000)); i, j = i[i != j], j[i != j]; t = S - S.mean(0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    # overlap of the hidden states against cosine similarity of the patterns
    r["structure"] = rank_corr((H[i] * H[j]).mean(1), (t[i] * t[j]).sum(1)) if len(np.unique((H[i[:2000]] * H[j[:2000]]).mean(1))) > 1 else 0.
    # numbers only
    return {q: (float(v) if isinstance(v, np.floating) else v) for q, v in r.items()}


# EXPERIMENTS: lists of (method, N, Ns, NL, NH, k, seed, rounds)
def jobs(a):
    # features: 816 = C(18,3) for random patterns as in the paper, 784 pixels for MNIST
    Ns = 816 if a.data == "random" else 784; seeds = range(a.seeds)
    # information against the number of patterns
    if a.what == "curve":
        return [(q, N, Ns, 18, 300, 3, s, 150) for s in seeds for N in (10, 25, 50, 100, 150, 200, 250, 300, 350, 400, 500, 650, 816) for q in ("hopfield", "pinv", "hebb", "error", "hebb-error", "input-mean", "balance")]
    # capacity against the number of hidden units, C(20,3) = 1,140 states
    if a.what == "size":
        return [(q, int(f * NH), 1140, 20, NH, 3, s, 150) for s in seeds for NH in (100, 200, 400, 800) for f in (.25, .5, .75, .9, 1, 1.25, 1.5, 2, 3, 5) if f * NH <= 1140 for q in ("pinv", "hebb-error", "input-mean")]
    # the network chooses the states: different k, also more patterns than states
    if a.what == "labels":
        return [("input-mean", N, Ns, 18, 300, k, s, 100) for s in seeds for k in (1, 2, 3, 5) for N in (10, 25, 50, 100, 200, 300, 500, 816, 1600, 3200)]
    # the large network of the paper's Figure 2: C(32,3) = 4,960 states
    return [(q, N, 4960, 32, 200, 3, s, 60) for s in seeds for N in (50, 100, 200, 400, 800, 1600, 3200, 4960) for q in ("pinv", "hebb-error", "input-mean")]


# EXPERIMENT settle: 100 random patterns; follow the clustering model round by round, for k = 1, 2, 3
def settle(rounds=300, N=100):
    # patterns; table of results
    S = np.random.default_rng(500).choice([-1., 1.], (N, 816)); out = {}
    # number of active labels
    for k in (1, 2, 3):
        # new network; patterns relative to their mean; directions spanned by the codes of the single labels
        m = MeshCluster(Ns=816, NH=300, NL=18, rule="input-mean"); m.s_mean = S.mean(0); X = S - m.s_mean; B = np.linalg.qr(np.sign(m.Wpg).astype(float))[0]; row = dict(round=[], rebuilt=[], drive_share=[], changes=[]); moved = 0.
        # FUNCTION rebuilt: part of the patterns that the decoder gives back
        rebuilt = lambda W, g: float((((m.g_to_h(g).astype(float) @ W.T / m.NH) * X).sum(1) / (X * X).sum(1)).mean())
        # training
        for t in range(1, rounds + 1):
            # states before and after the round; state changes per pattern so far
            g0 = m.assign(S, k); m.train_round_fast(S, k); g = m.assign(S, k); moved += (g != g0).any(1).mean()
            # hidden input, and its share inside the space of the single codes, which is all that the labels can read
            u = X @ m.Wps.T
            # store some rounds
            if t in (1, 2, 3, 5, 7, 10, 14, 20, 30, 50, 70, 100, 150, 200, 300): [row[q].append(v) for q, v in (("round", t), ("rebuilt", rebuilt(m.Wsp, g)), ("drive_share", float((((u @ B) ** 2).sum(1) / (u ** 2).sum(1)).mean())), ("changes", float(moved)))]
        # now the encoder is kept as it is and only the decoder goes on learning, with fixed states
        g = m.assign(S, k); W = m.Wps.copy(); row["frozen"] = []
        # the same rounds as above, continued
        for n in (1, 2, 3, 5, 10, 20, 50, 100, 200):
            # rounds since the last stored value; error_rule_given changes the encoder too, but it is not used any more
            error_rule_given(m, X, m.g_to_h(g).astype(float), n - (row["frozen"][-1][0] if row["frozen"] else 0)); row["frozen"].append((n, rebuilt(m.Wsp, g)))
        # one table per k
        out[f"k={k}"] = row; print(k, {q: np.round(v, 2).tolist() for q, v in row.items()}, flush=True)
    # all tables
    return out


# FUNCTION figure: figure 14
def figure(a):
    # helpers of the other figures; results
    import make_figures as F
    R = {q: json.loads((HERE / f"results/capacity_{q}.json").read_text()) for q in ("curve_random", "curve_mnist", "labels_random", "labels_mnist", "size_random", "large_random", "settle")}
    # method -> name, color, symbol, line
    LOOK = {"pinv": ("MESH paper: given states, pseudoinverse", "#222222", "s", "-"), "hebb": ("given states, Hebbian", "#9a9a9a", "v", "-"), "hebb-error": ("given states, Hebbian encoder, our decoder", "#c9a227", "D", "-"), "error": ("given states, our rule", "#d1661a", "P", "-"),
            "input-mean": ("clustering model (Input-mean)", "#1f5fa8", "o", "-"), "balance": ("clustering model (Balance)", "#2e8b6f", "^", "-"), "hopfield": ("Hopfield network", "#b03060", "x", "-")}
    # FUNCTION line: mean over the seeds with bars; rows filtered by the given values
    def line(ax, rows, q, look, label=None, x="N", scale=1., f=lambda v, n: v, **want):
        # matching rows and their x values
        rows = [r for r in rows if all(r.get(c) == v for c, v in want.items()) and q in r]; xs = sorted({r[x] for r in rows})
        # values per x
        v = [[f(r[q], r["N"]) for r in rows if r[x] == n] for n in xs]; mean = np.array([np.mean(u) for u in v])
        # line with bars from the lowest to the highest seed
        ax.errorbar(np.array(xs) / scale, mean, [mean - [min(u) for u in v], np.array([max(u) for u in v]) - mean], color=look[1], marker=look[2], ls=look[3], ms=4.5, lw=1.5, elinewidth=.8, label=label or look[0])
    # five rows of panels
    fig, ax = F.plt.subplots(5, 4, figsize=(16, 19.5), layout="constrained"); best = lambda l: (l[0] + ", settled decoder", l[1], l[2], ":")
    # rows 1 and 2: random patterns and MNIST
    for i, (d, name) in enumerate((("curve_random", "random patterns"), ("curve_mnist", "MNIST"))):
        # columns: information, rebuilt part, recognized with noise, fourth panel below
        for j, (q, title, y) in enumerate((("info_0", "Information per bit", "bits per bit") if i == 0 else ("cos_0", "Similarity to the stored image", "cosine similarity"), ("overlap_0", "Part of the pattern rebuilt", "overlap before the sign") if i == 0 else ("itself_0", "Closest to the right image", "fraction of images"), ("itself_0", "Closest to the right pattern", "fraction of patterns") if i == 0 else ("itself_10", "The same, 10% of the pixels flipped", "fraction of images"))):
            # all methods; a Hebbian decoder has no meaningful size, and the Hopfield network no decoder
            for m, l in LOOK.items():
                # skip what does not exist
                if not (m == "hopfield" and q != "info_0") and not (m == "hebb" and q == "overlap_0"): line(ax[i, j], R[d], q, l, method=m)
            # the clustering model with the best decoder for its states
            if q.replace("itself_10", "itself_0") in ("info_0", "overlap_0", "itself_0", "cos_0"): line(ax[i, j], R[d], "best_" + q, best(LOOK["input-mean"]), method="input-mean")
            # axis texts
            ax[i, j].set(title=f"{F.ABC[4 * i + j]}  {title}, {name}", xlabel="number of stored patterns N", ylabel=y, xscale="log", ylim=(-.03, 1.05)); ax[i, j].axvline(300, color=F.GREY, ls=":", lw=1)
    # theory for the pseudoinverse: everything up to N_H, then N_H / N
    n = np.geomspace(10, 816, 100); ax[0, 1].plot(n, np.minimum(1, 300 / n), color="#222222", lw=6, alpha=.15, label="theory: min(1, N_H / N)")
    # label of the dotted line
    ax[0, 0].text(310, 1.0, "N_H", color=F.GREY, fontsize=9)
    # structure of the hidden states
    for m in ("pinv", "input-mean", "balance"): line(ax[0, 3], R["curve_mnist"], "structure", LOOK[m], method=m)
    # axis texts
    ax[0, 3].set(title="d  Hidden states reflect similarity, MNIST", xlabel="number of stored patterns N", ylabel="rank correlation", xscale="log", ylim=(-.15, 1)); ax[1, 3].axis("off")
    # common legend in the free panel
    ax[1, 3].legend(*ax[0, 0].get_legend_handles_labels(), loc="center left", fontsize=9.5)
    # row 3: number of hidden units
    shades = {100: "#9ecae1", 200: "#6baed6", 400: "#3182bd", 800: "#08519c"}
    # paper, then the clustering model with its own and with the settled decoder
    for j, (m, q, t) in enumerate((("pinv", "overlap_0", "MESH paper"), ("input-mean", "overlap_0", "Clustering model"), ("input-mean", "best_overlap_0", "Clustering model, settled decoder"))):
        # one line per network size, x relative to N_H
        for NH, c in shades.items(): line(ax[2, j], R["size_random"], q, ("", c, "o", "-"), f"N_H = {NH}", scale=NH, method=m, NH=NH)
        # large network of the paper's Figure 2
        line(ax[2, j], R["large_random"], q, ("", "#d1661a", "D", "-"), "N_H = 200, N_L = 32", scale=200, method=m)
        # theory
        z = np.geomspace(.2, 25, 100); ax[2, j].plot(z, np.minimum(1, 1 / z), color="k", lw=6, alpha=.12, label="min(1, N_H / N)")
        # axis texts
        ax[2, j].set(title=f"{F.ABC[7 + j]}  {t}, random patterns", xlabel="N / N_H", ylabel="overlap before the sign", xscale="log", yscale="log", ylim=(.015, 1.3))
        # one legend for the three panels
        if j == 0: ax[2, j].legend(fontsize=8, loc="lower left")
    # total amount stored: number of patterns times rebuilt part, at the largest N of every size
    for m, q, l in (("pinv", "overlap_0", LOOK["pinv"]), ("hebb-error", "overlap_0", LOOK["hebb-error"]), ("input-mean", "overlap_0", LOOK["input-mean"]), ("input-mean", "best_overlap_0", best(LOOK["input-mean"]))):
        # best value over N for every network size
        v = [max(np.mean([r[q] * r["N"] for r in R["size_random"] if r["method"] == m and r["NH"] == NH and r["N"] == N]) for N in {r["N"] for r in R["size_random"] if r["method"] == m and r["NH"] == NH}) for NH in shades]
        # line
        ax[2, 3].plot(list(shades), v, color=l[1], marker=l[2], ls=l[3], ms=5, label=l[0])
    # reference: one pattern per hidden unit
    ax[2, 3].plot([100, 800], [100, 800], color="k", lw=6, alpha=.12, label="N_H"); ax[2, 3].set(title="k  Total amount stored, random patterns", xlabel="hidden units N_H", ylabel="N × overlap (whole patterns)", xscale="log", yscale="log", ylim=(20, 6000)); ax[2, 3].legend(fontsize=8, loc="upper left"); ax[2, 3].set_xticks([100, 200, 400, 800]); ax[2, 3].set_xticklabels([100, 200, 400, 800]); ax[2, 3].minorticks_off()
    # row 4: effect of k in the clustering model
    ks = {1: "#c9a227", 2: "#7a4fa3", 3: "#1f5fa8", 5: "#222222"}; from_n = {1: 18, 2: 153, 3: 816, 5: 8568}
    # states in use for both data sets, rebuilt part with the settled decoder
    for j, (d, q, t, y) in enumerate((("labels_random", "states", "States in use, random patterns", "different label sets"), ("labels_mnist", "states", "States in use, MNIST", "different label sets"), ("labels_random", "best_overlap_0", "Settled decoder, random patterns", "overlap before the sign"))):
        # one line per k
        for k, c in ks.items():
            # curve, and the number of available states
            line(ax[3, j], R[d], q, ("", c, "o", "-"), f"k = {k}", k=k)
            # dashed limit
            if q == "states" and k < 5: ax[3, j].axhline(from_n[k], color=c, ls="--", lw=.8)
        # axis texts
        ax[3, j].set(title=f"{F.ABC[11 + j]}  {t}", xlabel="number of stored patterns N", ylabel=y, xscale="log"); ax[3, j].legend(fontsize=8.5, loc="lower right" if j < 2 else "upper right")
    # one state per pattern
    for c in ax[3, :2]: c.plot([10, 3200], [10, 3200], color="k", lw=6, alpha=.12); c.set_yscale("log")
    # why the decoder does not catch up
    c = ax[3, 3]; w = R["settle"]["k=3"]; c.plot(w["round"], w["rebuilt"], "o-", color="#1f5fa8", ms=4, label="rebuilt part"); c.plot(w["round"], w["drive_share"], "s-", color="#d1661a", ms=4, label="share of the hidden input\nthat the labels can read"); c.plot([300 + n for n, _ in w["frozen"]], [v for _, v in w["frozen"]], "o:", color="#1f5fa8", ms=4, label="rebuilt part after the\nencoder has stopped learning")
    # axis texts
    c.axvline(300, color=F.GREY, ls=":", lw=1); c.set(title="o  Training of the clustering model, k = 3", xlabel="round", ylabel="fraction", ylim=(0, 1.5), yticks=(0, .25, .5, .75, 1)); c.legend(fontsize=8, loc="upper left")
    # row 5: similarity of the hidden states for 300 MNIST images in digit order
    lab = np.fromfile(f"{a.mnist}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int); i = np.random.default_rng(500).permutation(60000)[:300]; i = i[np.argsort(lab[i], kind="stable")]; S = load_mnist(a.mnist)[0][i].astype(float); x = S - S.mean(0); x /= np.linalg.norm(x, axis=1, keepdims=True); edge = np.cumsum(np.bincount(lab[i]))[:-1]
    # input similarity, then the hidden states of three networks
    mats = [("p  Input images", x @ x.T)]
    # paper with given states, clustering model with k = 3 and 5
    for name, q, k in (("q  Hidden states, MESH paper, k = 3", "pinv", 3), ("r  Hidden states, clustering model, k = 3", "input-mean", 3), ("s  Hidden states, clustering model, k = 5", "input-mean", 5)): m, g = store(q, S, 18, 300, k, 0, 150); H = m.g_to_h(g).astype(float); mats.append((name, H @ H.T / 300))
    # draw them
    for c, (name, M) in zip(ax[4], mats): h = F.mat(c, M, name, groups=edge)
    # color bar
    F.bar(fig, h, ax[4, 3], "cosine similarity")
    # write figure 14
    F.save(fig, "fig14_capacity", "Figure 14. How many patterns can be recalled? N patterns are stored and each is used as cue. Unless stated: 18 labels, k = 3 (816 states), N_H = 300 hidden units, 816 (random) or 784 (MNIST) features, as in the MESH paper. Methods: see legend; 'given states' means that every pattern gets its own label set in advance, while the clustering model chooses the set from the input. Settled decoder: best least-squares decoder for the states that the model has chosen. (a) y: information per input bit, 1 + p log2 p + (1 - p) log2(1 - p), with p the fraction of wrong bits. (b) y: overlap of decoded (before the sign) and stored pattern, 1 = completely rebuilt; gray band: theory. (c) y: fraction of patterns whose decoded pattern is closest to the right one of all stored patterns. (d) y: rank correlation between the overlap of two hidden states and the similarity of the two images. (e) y: cosine similarity of decoded and stored image, both relative to the mean image. (f, g) as c for MNIST, cue without or with 10% flipped pixels. Dotted: N = N_H. (h-j) x: N divided by the number of hidden units; y as in b, both logarithmic; 20 labels, k = 3, 1,140 features; orange: 32 labels, 4,960 features. (k) y: number of patterns times overlap, largest value over all N. (l, m) y: number of different label sets chosen by the clustering model; dashed: number of available sets for k = 1, 2, 3; gray band: one set per pattern. (n) as b, for different k. (o) 100 random patterns; x: training round; blue: rebuilt part; orange: share of the squared hidden input that lies in the space of the single-label codes; after round 300 only the decoder learns. (p-s) Sample × sample: x and y are the same 300 images in digit order; color: cosine similarity of the images (p) or of their hidden states (q-s). Mean of 3 seeds (h-k: 2, orange and o: 1); bars: lowest and highest seed.")
    # keep the caption with the others
    f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("curve", "size", "labels", "large", "settle", "figure")); p.add_argument("--data", default="random", choices=("random", "mnist"))
    # number of seeds and place of the MNIST files
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); a = p.parse_args()
    # the two special cases
    if a.what == "figure": figure(a); raise SystemExit
    # training followed round by round
    if a.what == "settle": (HERE / "results/capacity_settle.json").write_text(json.dumps(settle())); raise SystemExit
    # output file; rows collected so far
    f = HERE / f"results/capacity_{a.what}_{a.data}.json"; rows = []
    # attractor check of all networks that are used, before anything is learned
    for NL, NH, k in sorted({j[3:6] for j in jobs(a)}): print("attractors", NL, NH, k, {q: MeshCluster(Ns=1, NH=NH, NL=NL).check_attractors(k, flip=q) for q in (0., .1, .2)}, flush=True)
    # all jobs, saved after every step
    for j in jobs(a): rows.append(one(a, *j)); f.write_text(json.dumps(rows)); print({q: (round(v, 3) if isinstance(v, float) else v) for q, v in rows[-1].items() if q in ("method", "N", "NH", "k", "states", "rank", "info_0", "overlap_0", "cos_0", "recovered_0", "itself_0", "best_info_0", "best_overlap_0", "best_itself_0", "moving", "info_10", "structure")}, flush=True)
