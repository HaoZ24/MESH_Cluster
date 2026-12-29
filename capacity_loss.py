"""Where does the clustering model lose capacity, and does it have a cliff? Follow-up to capacity.py.

  scaffold   stable label sets against the number of hidden units N_H: the critical N_H of the MESH paper (theorem 4.1)
  loss       N patterns, training in one or two phases with the same error rule; separates the causes of loss
  noise      as loss, with 10% flipped features in the cue
  units      fixed number of patterns, N_H from 50 to 1600

Two-phase training: first T1 rounds as usual (encoder and decoder learn, states are chosen anew in every round), then the
encoder is kept as it is, every pattern keeps its state, and only the decoder learns for T2 rounds, with the same rule and step.
"least squares" is the end point of phase 2 for T2 -> infinity. It is computed directly only as a reference.

    python capacity_loss.py scaffold
    python capacity_loss.py loss  --data random
    python capacity_loss.py loss  --data mnist --mnist path/to/MNIST/raw
    python capacity_loss.py noise
    python capacity_loss.py units
    python capacity_loss.py figure    figure 16, from the saved results
"""
# command line, files
import argparse, json
# arrays
import numpy as np
# number of combinations
from math import comb
# the model and the functions of the first capacity test
from mesh_core import MeshCluster, rank_corr, state_id
from capacity import HERE, info, recall, patterns, store
# scores for overlapping labels
from soft_scores import soft_ari


# FUNCTION decoder_only: error rule for the decoder; the states H of the patterns X are fixed
def decoder_only(m, X, H, rounds, block=250):
    # repeat for all rounds
    for _ in range(rounds):
        # new random order
        order = m.order.permutation(len(X))
        # blocks of patterns, solved exactly as one after the other
        for a in range(0, len(X), block):
            # errors of the block, as in capacity.error_rule_given
            i = order[a:a + block]; h = H[i]; e = np.linalg.solve(np.eye(len(i)) + m.eta * np.tril(h @ h.T / m.NH, -1), X[i] - h @ m.Wsp.T / m.NH)
            # only the decoder changes
            m.Wsp += m.eta * (e.T @ h)


# FUNCTION scaffold: fraction of label sets that survive 20% wrong hidden units
def scaffold(NL, k, NH, seed, n=1000, flip=.2):
    # network without features; n random label sets
    m = MeshCluster(Ns=1, NH=NH, NL=NL, seed=seed); rng = np.random.default_rng(seed); g = np.zeros((n, NL), np.float32); np.put_along_axis(g, rng.random((n, NL)).argsort(1)[:, :k], 1, 1)
    # hidden state with noise, one pass through the scaffold
    h = m.g_to_h(g); out = m.g_to_h(m.h_to_g(h * np.where(rng.random(h.shape) < flip, -1, 1), k))
    # criterion of the paper: at most 0.6% wrong hidden units
    return float(((out != h).mean(1) <= .006).mean())


# FUNCTION measure: recall and structure of the present network; prefix names the training stage
def measure(m, S, g, k, prefix, y=None):
    # recall without noise and with 10% flipped features
    a, b = (recall(m, S, g, k, f, np.random.default_rng(0)) for f in (0., .1))
    # overlap, information, cosine, right pattern closest; the last also with noise
    r = {f"{prefix}overlap": a["overlap"], f"{prefix}info": a["info"], f"{prefix}cos": a["cos"], f"{prefix}itself": a["itself"], f"{prefix}itself_noise": b["itself"], f"{prefix}info_noise": b["info"]}
    # does the hidden state reflect the similarity of the patterns?
    rng = np.random.default_rng(1); i, j = rng.integers(0, len(S), (2, 100000)); i, j = i[i != j], j[i != j]; H = m.g_to_h(g); t = S - S.mean(0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    # rank correlation over pairs; agreement with the digits
    r[f"{prefix}structure"] = rank_corr(np.round((H[i] * H[j]).mean(1), 5), (t[i] * t[j]).sum(1)); r[f"{prefix}states"] = int(state_id(g).max() + 1)
    # only for MNIST
    if y is not None: r[f"{prefix}ari"] = soft_ari(g.astype(float), y)
    # all numbers
    return r


# FUNCTION two_phase: usual training for T1 rounds, then decoder only; measured after every stage
def two_phase(S, y, T1, NL, NH, k, seed, steps=(150, 1000)):
    # network; mean input; usual training
    S = S.astype(np.float64); m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule="input-mean"); m.s_mean = S.mean(0); [m.train_round_fast(S, k) for _ in range(T1)]
    # states after phase 1, and all measures
    g = m.assign(S, k); H = m.g_to_h(g).astype(np.float64); X = S - m.s_mean; r = measure(m, S, g, k, "one_", y); done = 0
    # phase 2, measured after 150 and after 1000 rounds
    for n in steps: decoder_only(m, X, H, n - done); done = n; r.update({f"two{n}_{q}": v for q, v in recall(m, S, g, k, 0., np.random.default_rng(0)).items() if q in ("overlap", "info", "cos", "itself")})
    # its end point
    m.Wsp = X.T @ np.linalg.pinv(H.T) * m.NH; r.update({f"limit_{q}": v for q, v in recall(m, S, g, k, 0., np.random.default_rng(0)).items() if q in ("overlap", "info", "cos", "itself")})
    # the end point with 10% flipped features in the cue
    q = recall(m, S, g, k, .1, np.random.default_rng(0)); r.update(limit_info_noise=q["info"], limit_state_noise=q["right_state"])
    # rank of the states: what the end point can reach
    r["rank"] = int(np.linalg.matrix_rank(H)); return r


# caption of figure 16
CAPTION = ("Figure 16. Two capacities, the cliff test and the causes of loss. (a, b) Scaffold alone, no patterns stored. x: number of hidden units N_H; y: fraction of 1,000 random label sets that are restored with at most 0.6% wrong hidden units after 20% of the hidden units were flipped (criterion of the MESH paper). Legend: number of labels or k, and number of possible sets. "
           "(c) Random patterns, 18 labels, k = 3. x: N_H; y: overlap of the decoded pattern before the sign with the stored one; N patterns stored. (d, e) Cliff test with random patterns, N_H = 300. x: number of stored patterns N; y: N times the information per input bit, that is, everything that is stored, in units of one perfect pattern. A horizontal line = every pattern loses quality but nothing is lost in total; a drop to near zero = cliff. Two phases in (e): decoder at the end point of phase 2. "
           "(f) Random patterns. y: as in c. Blue: usual training, encoder and decoder learn. Orange: then the encoder and the states are kept and only the decoder learns with the same rule. Dotted: end point of this second phase for infinitely many rounds. Gray band: largest possible value if every pattern has its own state. (g) The same for MNIST; y: cosine similarity of decoded and stored image, both relative to the mean image. "
           "(h, i) MNIST, encoder learning for 0, 5 or 150 rounds. (h) y: rank correlation between overlap of hidden states and similarity of images. (i) y: as in g, after 1,000 further rounds of the decoder. Bars: lowest and highest seed.")


# FUNCTION figure: critical number of hidden units, cliff test, causes of loss
def figure():
    # style; results of this file and of capacity.py
    import make_figures as F
    get = lambda n: json.loads((HERE / f"results/{n}.json").read_text()); fig, ax = F.plt.subplots(3, 3, figsize=(15, 13), layout="constrained")
    # FUNCTION curve: mean over the seeds, bars from the lowest to the highest seed
    def curve(c, rows, x, f, color, label, mark="o", ls="-", **want):
        # matching rows
        rows = [r for r in rows if all(r[q] == v for q, v in want.items())]; xs = sorted({r[x] for r in rows}); v = [[f(r) for r in rows if r[x] == n] for n in xs]; y = np.array([np.mean(u) for u in v])
        # line
        c.errorbar(xs, y, [y - [min(u) for u in v], np.array([max(u) for u in v]) - y], color=color, marker=mark, ls=ls, ms=4.5, lw=1.6, elinewidth=.8, label=label)
    # a, b: stable label sets; different numbers of labels, then different k
    R = get("capacity_loss_scaffold_random"); shade = ["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08306b"]
    for (NL, c) in zip((12, 18, 24, 32, 40), shade): curve(ax[0, 0], R, "NH", lambda r: r["stable"], c, f"{NL} labels, {comb(NL, 3):,} sets", NL=NL, k=3)
    for (k, c) in zip((2, 3, 5, 8), ("#7a4fa3", "#1f5fa8", "#222222", "#c9a227")): curve(ax[0, 1], R, "NH", lambda r: r["stable"], c, f"k = {k}, {comb(32, k):,} sets", NL=32, k=k)
    # axis texts
    for c, t in zip(ax[0], ("a  Scaffold: stable label sets, k = 3", "b  Scaffold: stable label sets, 32 labels")): c.set(title=t, xlabel="number of hidden units N_H", ylabel="fraction of stable sets", xscale="log", ylim=(-.03, 1.05)); c.legend(fontsize=8.5, loc="lower right")
    # c: recall against N_H for a fixed number of patterns
    U = get("capacity_loss_units_random")
    for N, ls in ((100, "-"), (300, ":")):
        for q, c, l, mk in (("pinv_overlap", "#222222", "MESH paper", "s"), ("two150_overlap", "#d1661a", "two phases", "D"), ("one_overlap", "#1f5fa8", "one phase", "o")): curve(ax[0, 2], U, "NH", lambda r: r[q], c, f"{l}, N = {N}", mk, ls, N=N)
    # axis texts
    ax[0, 2].set(title="c  Stored patterns: overlap at fixed N", xlabel="number of hidden units N_H", ylabel="overlap before the sign", xscale="log", ylim=(-.03, 1.45), yticks=(0, .2, .4, .6, .8, 1)); ax[0, 2].legend(fontsize=8.5, ncol=2, loc="upper left")
    # d, e: cliff test, total information, without and with noise in the cue
    C = get("capacity_curve_random"); L = get("capacity_loss_loss_random"); M = get("capacity_loss_loss_mnist")
    for c, q, t in ((ax[1, 0], "0", "d  Total information, clean cue"), (ax[1, 1], "10", "e  Total information, 10% of the cue flipped")):
        # methods of the first test
        for m, col, l, mk in (("pinv", "#222222", "MESH paper", "s"), ("hopfield", "#b03060", "Hopfield network", "x"), ("input-mean", "#1f5fa8", "clustering model, one phase", "o")): curve(c, C, "N", lambda r: r["N"] * r["info_" + q], col, l, mk, method=m)
        # two phases, measured with a clean cue
        if q == "0": curve(c, [r for r in L if r["N"] <= 3200], "N", lambda r: r["N"] * r["two1000_info"], "#d1661a", "clustering model, two phases", "D", T1=150)
        # two phases with a noisy cue
        else: curve(c, get("capacity_loss_noise_random"), "N", lambda r: r["N"] * r["limit_info_noise"], "#d1661a", "two phases, encoder 150 rounds", "D", T1=150); curve(c, get("capacity_loss_noise_random"), "N", lambda r: r["N"] * r["limit_info_noise"], "#2e8b6f", "two phases, encoder 5 rounds", "^", T1=5)
        # axis texts
        c.set(title=t, xlabel="number of stored patterns N", ylabel="N × information per bit", xscale="log", xlim=(8, 4000), ylim=(-10, 440)); c.legend(fontsize=8.5, loc="upper left")
    # f, g: causes of loss, random patterns and MNIST
    for c, D, t, y, q in ((ax[1, 2], L, "f  Causes of loss, random patterns", "overlap before the sign", "overlap"), (ax[2, 0], M, "g  The same, MNIST", "cosine to the stored image", "cos")):
        # bound for one state per pattern
        n = np.geomspace(25, 3200, 100)
        if q == "overlap": c.plot(n, np.minimum(1, 300 / n), color="k", lw=6, alpha=.12, label="bound min(1, N_H / N)")
        # end point, decoder only, usual training
        curve(c, D, "N", lambda r: r["limit_" + q], "#222222", "end point of phase 2 (least squares)", "s", ":", T1=150); curve(c, D, "N", lambda r: r["two1000_" + q], "#d1661a", "then decoder only, 1,000 rounds", "D", T1=150); curve(c, D, "N", lambda r: r["one_" + q], "#1f5fa8", "encoder and decoder, 150 rounds", T1=150)
        # axis texts
        c.set(title=t, xlabel="number of stored patterns N", ylabel=y, xscale="log", ylim=(-.03, 1.5), yticks=(0, .2, .4, .6, .8, 1)); c.legend(fontsize=8.5, loc="upper right")
    # h, i: length of the first phase on MNIST: structure, recall after phase 2
    for c, q, t, y in ((ax[2, 1], "one_structure", "h  Hidden states reflect similarity, MNIST", "rank correlation"), (ax[2, 2], "two1000_cos", "i  Recall after phase 2, MNIST", "cosine to the stored image")):
        for T1, col in ((0, "#9a9a9a"), (5, "#2e8b6f"), (150, "#1f5fa8")): curve(c, M, "N", lambda r: r[q], col, f"encoder learns for {T1} rounds", T1=T1)
        # axis texts
        c.set(title=t, xlabel="number of stored patterns N", ylabel=y, xscale="log", ylim=(-.03, 1.05)); c.legend(fontsize=8.5, loc="upper left" if q == "one_structure" else "lower left")
    # write figure 16
    F.save(fig, "fig16_capacity_loss", CAPTION)
    # keep the caption with the others
    f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("scaffold", "loss", "noise", "units", "figure")); p.add_argument("--data", default="random", choices=("random", "mnist")); p.add_argument("--seeds", type=int, default=2); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); a = p.parse_args()
    # only the figure, from the saved results
    if a.what == "figure": figure(); raise SystemExit
    # results and their file
    rows = []; f = HERE / f"results/capacity_loss_{a.what}_{a.data}.json"
    # stable label sets
    if a.what == "scaffold":
        # sizes of the label layer, with k = 3, and larger k
        for NL, k in ((12, 3), (18, 3), (24, 3), (32, 3), (40, 3), (32, 2), (32, 5), (32, 8)):
            # hidden units, seeds
            for NH in (25, 50, 75, 100, 150, 200, 300, 400, 600, 800, 1200, 2000): rows.append(dict(NL=NL, k=k, NH=NH, total=comb(NL, k), stable=float(np.mean([scaffold(NL, k, NH, s) for s in range(5)]))))
            # print one line per label layer
            print(NL, k, comb(NL, k), [round(r["stable"], 2) for r in rows[-12:]], flush=True)
    # causes of loss
    if a.what == "loss":
        # digits of the training images
        lab = np.fromfile(f"{a.mnist}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int) if a.data == "mnist" else None
        # seeds, numbers of patterns
        for s in range(a.seeds):
            # up to four times the number of available states
            for N in (25, 50, 100, 200, 300, 500, 816, 1600, 3200):
                # same patterns as in capacity.py; digits in the same order
                S = patterns(a, N, 816 if a.data == "random" else 784, s); y = lab[np.random.default_rng(500 + s).permutation(60000)[:N]] if lab is not None else None
                # no encoder learning, short and usual first phase
                for T1 in (0, 5, 150):
                    # train, measure, save
                    rows.append(dict(N=N, T1=T1, seed=s, **two_phase(S, y, T1, 18, 300, 3, s))); f.write_text(json.dumps(rows)); print({q: (round(v, 3) if isinstance(v, float) else v) for q, v in rows[-1].items() if q in ("N", "T1", "one_overlap", "one_info", "two150_overlap", "two1000_overlap", "two1000_info", "limit_overlap", "one_structure", "one_ari", "one_states")}, flush=True)
    # noise in the cue after two phases; the end point of phase 2 is used, so no rounds of the decoder are needed
    if a.what == "noise":
        # seeds, patterns, length of the first phase
        for s in range(a.seeds):
            for N in (25, 50, 100, 200, 300, 400, 500, 650, 816, 1600, 3200):
                for T1 in (5, 150): rows.append(dict(N=N, T1=T1, seed=s, **two_phase(patterns(a, N, 816, s), None, T1, 18, 300, 3, s, ()))); f.write_text(json.dumps(rows)); print({q: (round(v, 3) if isinstance(v, float) else v) for q, v in rows[-1].items() if q in ("N", "T1", "one_info_noise", "limit_info", "limit_info_noise", "limit_state_noise")}, flush=True)
    # number of hidden units
    if a.what == "units":
        # seeds, patterns, hidden units
        for s in range(a.seeds):
            for N in (100, 300):
                for NH in (50, 100, 200, 300, 400, 800, 1600):
                    # clustering model in one and two phases; method of the paper with given states
                    S = patterns(a, N, 816, s); r = two_phase(S, None, 150, 18, NH, 3, s, (150,)); m, g = store("pinv", S, 18, NH, 3, s, 0); q = recall(m, S, g, 3, 0., np.random.default_rng(0))
                    # save
                    rows.append(dict(N=N, NH=NH, seed=s, scaffold=scaffold(18, 3, NH, s), pinv_overlap=q["overlap"], pinv_info=q["info"], pinv_state=q["right_state"], **r)); f.write_text(json.dumps(rows)); print({q: (round(v, 3) if isinstance(v, float) else v) for q, v in rows[-1].items() if q in ("N", "NH", "scaffold", "pinv_overlap", "one_overlap", "two150_overlap", "limit_overlap")}, flush=True)
    # final file
    f.write_text(json.dumps(rows))
