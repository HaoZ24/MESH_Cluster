"""Does training converge, and does it help to let one weight matrix converge before the other learns?

The error rule changes the encoder W_ps and the decoder W_sp by the same error e = x - W_sp h_g / N_H:
    decoder  += eta e h_g^T          encoder  += eta h_g e^T
For fixed states the decoder has converged when the sum of e h_g^T over all patterns is 0. The encoder change of a whole round
is the transpose of the same sum, so it is 0 as well.

  long       usual training for 3,000 rounds, k = 1 and k = 3: overlap, and patterns that change their state in a round
  resume     converged point (decoder at its end point), then usual training again: is the point stable?
  sets       states and both weight matrices in turn, each step to convergence, as in k-means
  rounds     decoder alone, round by round, against its end point (pseudoinverse)
  cycles     encoder alone for 100 rounds and decoder alone for 300 or 1,000 rounds in turn, no pseudoinverse
  schedule   different orders of learning compared, random patterns and MNIST

    python alternate.py --mnist path/to/MNIST/raw            # all runs, about 20 minutes
    python alternate.py --mnist path/to/MNIST/raw figure     # figure 18
    python alternate.py --mnist path/to/MNIST/raw real       # rounds and cycles, about 45 minutes
    python alternate.py --mnist path/to/MNIST/raw real-figure    # figure 23
"""
# command line, files
import argparse, json
# arrays
import numpy as np
# the model, stimuli, recall, decoder-only learning and measures of the earlier capacity tests
from mesh_core import MeshCluster
from capacity import HERE, patterns, recall, hopfield, info
from capacity_loss import decoder_only, measure

# size of all networks: 300 hidden units, 18 labels
NH, NL = 300, 18


# FUNCTION net: new network that has already adapted to the mean input of S
def net(S, seed): m = MeshCluster(Ns=S.shape[1], NH=NH, NL=NL, seed=seed, rule="input-mean"); m.s_mean = S.mean(0); return m


# FUNCTION states: hidden states for the present labels
def states(m, S, k): return m.g_to_h(m.assign(S, k)).astype(np.float64)


# FUNCTION overlap: part of the patterns that is rebuilt
def overlap(m, S, k): return recall(m, S, m.assign(S, k), k, 0., np.random.default_rng(0))["overlap"]


# FUNCTION decoder_end: end point of the error rule for the decoder with fixed states H, from the present weights
def decoder_end(m, X, H): m.Wsp += m.NH * (np.linalg.pinv(H, rcond=1e-8) @ (X - H @ m.Wsp.T / m.NH)).T


# FUNCTION encoder_end: the same for the encoder, with the error of what the encoder itself has stored
def encoder_end(m, X, H): m.Wps += m.NH * np.linalg.pinv(H, rcond=1e-8) @ (X - H @ m.Wps / m.NH)


# FUNCTION encoder_only: decoder fixed; every round chooses the states anew and changes the encoder with the usual error
def encoder_only(m, S, k, rounds):
    # patterns relative to their mean
    X = S - m.s_mean
    # the decoder does not change, so the order of the patterns does not matter
    for _ in range(rounds): H = states(m, S, k); m.Wps += m.eta * (H.T @ (X - H @ m.Wsp.T / m.NH))


# FUNCTION usual: usual training; measured after the given rounds
def usual(m, S, k, marks, g0=None):
    # results
    out = []
    for r in range(1, max(marks) + 1):
        # one round; states used in it
        g = m.train_round_fast(S, k)
        # overlap, patterns that would now get another state, patterns that have left the state g0
        if r in marks: new = m.assign(S, k); out.append(dict(round=r, overlap=overlap(m, S, k), moving=float((new != g).any(1).mean()), left=float((new != g0).any(1).mean()) if g0 is not None else None))
    # one entry per mark
    return out


# FUNCTION sets: states and both weights in turn, each to convergence
def sets(S, k, seed, cycles=30):
    # five usual rounds give a reasonable start
    m = net(S, seed); X = S - m.s_mean; [m.train_round_fast(S, k) for _ in range(5)]; g = m.assign(S, k); out = []
    # part of the patterns that the decoder does not explain
    err = lambda H: float(((X - H @ m.Wsp.T / m.NH) ** 2).sum() / (X ** 2).sum())
    for c in range(cycles):
        # weights to convergence, then new states
        H = m.g_to_h(g).astype(np.float64); decoder_end(m, X, H); encoder_end(m, X, H); new = m.assign(S, k)
        # error before and after the new choice of states
        out.append(dict(cycle=c + 1, learned=err(H), chosen=err(m.g_to_h(new).astype(np.float64)), moving=float((new != g).any(1).mean()))); g = new
    # one entry per cycle
    return out


# FUNCTION schedule: one order of learning; returns the network
def schedule(name, S, seed, k=3):
    # new network
    m = net(S, seed); X = S - m.s_mean
    # usual training
    if name == "usual, 150 rounds": [m.train_round_fast(S, k) for _ in range(150)]
    # a few usual rounds, then 1,000 rounds for the decoder alone
    if name == "usual 5, then decoder": [m.train_round_fast(S, k) for _ in range(5)]; decoder_only(m, X, states(m, S, k), 1000)
    # 100 rounds for the encoder alone with the fixed random decoder, then 1,000 rounds for the decoder alone
    if name == "encoder 100, then decoder": encoder_only(m, S, k, 100); decoder_only(m, X, states(m, S, k), 1000)
    # in every cycle one usual round and n rounds for the decoder alone
    if name.startswith("1 usual"): n = int(name.split()[3]); [(m.train_round_fast(S, k), decoder_only(m, X, states(m, S, k), n)) for _ in range(60)]
    # trained network
    return m


# FUNCTION first_phase: the part that fixes the states; "A" = 5 usual rounds, "B" = 100 rounds of the encoder alone
def first_phase(S, seed, name, k=3):
    # new network
    m = net(S, seed)
    # one of the two starts
    if name == "A": [m.train_round_fast(S, k) for _ in range(5)]
    else: encoder_only(m, S, k, 100)
    return m


# FUNCTION rounds: decoder alone, measured after the given numbers of rounds, and its end point from the pseudoinverse
def rounds(S, seed, name, marks=(10, 30, 100, 300, 1000, 3000)):
    # overlap and cosine similarity of the decoded patterns
    X = S - S.mean(0); score = lambda m: [round(float(measure(m, S, m.assign(S, 3), 3, "", None)[q]), 3) for q in ("overlap", "cos")]
    # end point
    m = first_phase(S, seed, name); H = states(m, S, 3); decoder_end(m, X, H); out = dict(pinv=score(m), track=[]); end = H @ m.Wsp.T / NH
    # the same start, now round by round with the error rule
    m = first_phase(S, seed, name); done = 0
    for n in marks: decoder_only(m, X, H, n - done); done = n; out["track"].append([n, *score(m), round(float(((H @ m.Wsp.T / NH - end) ** 2).sum() / (X ** 2).sum()), 4)])
    # both
    return out


# FUNCTION cycles: encoder alone and decoder alone in turn, all updates made round by round
def cycles(S, seed, n, count=5):
    # new network
    m = net(S, seed); X = S - m.s_mean; before = None; out = []
    for c in range(count):
        # 100 rounds of the encoder, n rounds of the decoder
        encoder_only(m, S, 3, 100); g = m.assign(S, 3); decoder_only(m, X, states(m, S, 3), n); q = measure(m, S, g, 3, "", None)
        # quality, number of states, patterns whose state differs from the last cycle
        out.append([c + 1, round(q["overlap"], 3), round(q["cos"], 3), len({tuple(v) for v in g}), None if before is None else round(float((g != before).any(1).mean()), 2)]); before = g
    # one entry per cycle
    return out


# all orders of learning
ORDERS = ("usual, 150 rounds", "encoder 100, then decoder", "usual 5, then decoder", "1 usual + 5 decoder", "1 usual + 20 decoder", "1 usual + 50 decoder")

# caption of figure 18
CAPTION = ("Figure 18. Cliff, convergence and alternating training. Random patterns, 18 labels, k = 3, N_H = 300, unless stated. (a) x: number of stored patterns N; y: fraction of wrong features after recall, cue = stored pattern; 0.5 = chance. Dotted: Hopfield network with cues that were never stored. Gray band: theory for the MESH paper's method. (b) y: N times the information per feature; dashed: value that the theory reaches for large N, N_H / (pi ln 2). "
           "(c) Usual training, encoder and decoder together. x: round; y: overlap of the decoded pattern before the sign with the stored one. (d) y: fraction of patterns that would get another state after the round. (e) Start at a converged point (5 or 150 usual rounds, then the decoder to its end point), then usual training again. x: rounds of the new training; y: overlap. Solid: 150 rounds before, dashed: 5 rounds. "
           "(f) States and both weight matrices in turn, each step to convergence. x: cycle; y: squared error of the decoded patterns / squared size of the patterns, 100 patterns; circles: after learning, crosses: after the new choice of states. (g, h) Orders of learning. 'usual': encoder and decoder together; 'encoder 100, then decoder': encoder alone with the random decoder fixed, then 1,000 rounds for the decoder alone; 'usual 5, then decoder': also 1,000 rounds; '1 usual + n decoder': 60 cycles. (g) Random patterns, x: overlap. (h) MNIST, 300 images, x: value of three measures: cosine similarity of decoded and stored image, rank correlation of hidden states and images, ARI with the digits. Mean of 2 seeds (a, b: 3; e: single seeds).")


# FUNCTION figure: figure 18
def figure(R):
    # style; results of the first capacity test
    import make_figures as F
    C = json.loads((HERE / "results/capacity_curve_random.json").read_text()); fig = F.plt.figure(figsize=(18, 8.8), layout="constrained"); up, down = fig.subfigures(2, 1); ax = [*up.subplots(1, 4), *down.subplots(1, 4)]; blue = {50: "#9ecae1", 100: "#4292c6", 300: "#08306b"}
    # FUNCTION mean: x values and means over the seeds
    def mean(rows, x, f): xs = sorted({r[x] for r in rows}); return xs, [np.mean([f(r) for r in rows if r[x] == v]) for v in xs]
    # a: wrong features; b: total information
    for m, c, l, mk in (("pinv", "#222222", "MESH paper", "s"), ("hopfield", "#b03060", "Hopfield network", "x"), ("input-mean", "#1f5fa8", "clustering model, usual training", "o")):
        # rows of one method
        q = [r for r in C if r["method"] == m]; ax[0].plot(*mean(q, "N", lambda r: r["wrong_0"]), color=c, marker=mk, label=l); ax[1].plot(*mean(q, "N", lambda r: r["N"] * r["info_0"]), color=c, marker=mk, label=l)
    # control: cues that were never stored
    for a, f in ((ax[0], lambda r: r["wrong"]), (ax[1], lambda r: r["N"] * r["info"])): a.plot(*mean(R["novel"], "N", f), color="#b03060", ls=":", label="Hopfield, cue never stored")
    # theory of the paper's method: overlap r = N_H / N, wrong features = P(normal < -sqrt(r / (1 - r)))
    from scipy.stats import norm
    n = np.geomspace(301, 3200, 200); r = NH / n; p = norm.cdf(-np.sqrt(r / (1 - r))); ax[0].plot(n, p, color="k", lw=6, alpha=.12); ax[1].plot(n, n * info(p), color="k", lw=6, alpha=.12); ax[1].axhline(NH / (np.pi * np.log(2)), color="k", ls="--", lw=.9)
    # texts
    ax[0].set(title="a  Error after recall", xlabel="number of stored patterns N", ylabel="fraction of wrong features", xscale="log", ylim=(-.02, .72), yticks=(0, .1, .2, .3, .4, .5)); ax[1].set(title="b  Total information", xlabel="number of stored patterns N", ylabel="N × information per feature", xscale="log", ylim=(-8, 450)); [a.legend(fontsize=8.5, loc="upper left") for a in ax[:2]]
    # c, d: long training
    for k, ls in ((1, "--"), (3, "-")):
        for N, c in blue.items():
            # rounds of all seeds
            q = [w for r in R["long"] if r["k"] == k and r["N"] == N for w in r["track"]]
            ax[2].plot(*mean(q, "round", lambda w: w["overlap"]), color=c, ls=ls, marker="o", ms=3.5, label=f"k = {k}, N = {N}"); ax[3].plot(*mean(q, "round", lambda w: w["moving"]), color=c, ls=ls, marker="o", ms=3.5, label=f"k = {k}, N = {N}")
    # texts
    ax[2].set(title="c  Usual training for 3,000 rounds", xlabel="round", ylabel="overlap before the sign", xscale="log", ylim=(-.02, 1), yticks=(0, .25, .5, .75, 1)); ax[3].set(title="d  Patterns that still change their state", xlabel="round", ylabel="fraction of patterns", xscale="log", ylim=(-.02, .6)); [a.legend(fontsize=8.5, ncol=2, loc="upper left") for a in ax[2:4]]
    # e: is the converged point stable?
    for r in R["resume"]:
        # one line per run; the start is drawn at 0.7 on the logarithmic axis
        ax[4].plot([.7] + [w["round"] for w in r["track"]], [r["start"]] + [w["overlap"] for w in r["track"]], color=blue[r["N"]], ls="-" if r["T1"] == 150 else "--", marker="o", ms=3, lw=1.2, label=f"N = {r['N']}" if r["T1"] == 150 and r["seed"] == 0 else None)
    # texts
    ax[4].set(title="e  Usual training again from a converged point", xlabel="further rounds (left end: start)", ylabel="overlap before the sign", xscale="log", ylim=(-.02, 1.05)); ax[4].legend(fontsize=8.5, loc="lower left")
    # f: alternation of states and weights
    for k, c in ((1, "#c9a227"), (3, "#1f5fa8")):
        # both half steps of a cycle
        q = [w for r in R["sets"] if r["k"] == k and r["N"] == 100 for w in r["track"]]
        ax[5].plot(*mean(q, "cycle", lambda w: w["learned"]), color=c, marker="o", ms=3.5, label=f"k = {k}, after learning"); ax[5].plot(*mean(q, "cycle", lambda w: w["chosen"]), color=c, marker="x", ms=5, ls="--", label=f"k = {k}, after new states")
    # texts
    ax[5].set(title="f  States and weights in turn", xlabel="cycle", ylabel="relative squared error", ylim=(-.05, 3.9)); ax[5].legend(fontsize=8.5, ncol=2, loc="upper left")
    # g, h: orders of learning
    y = np.arange(len(ORDERS))[::-1]; pick = lambda d, N, o, q: [r[q] for r in R["schedule"] if r["data"] == d and r["N"] == N and r["order"] == o]
    for N, c, s in ((100, "#4292c6", .12), (300, "#08306b", -.12)): ax[6].scatter([np.mean(pick("random", N, o, "overlap")) for o in ORDERS], y + s, color=c, s=45, label=f"N = {N}")
    for q, c, mk, l in (("cos", "#1f5fa8", "o", "similarity to the image"), ("structure", "#d1661a", "D", "rank correlation"), ("ari", "#2e8b6f", "^", "ARI")): ax[7].scatter([np.mean(pick("mnist", 300, o, q)) for o in ORDERS], y, color=c, marker=mk, s=45, label=l)
    # texts
    for a, t, x in ((ax[6], "g  Order of learning, random patterns", "overlap before the sign"), (ax[7], "h  Order of learning, MNIST", "value")): a.set(title=t, xlabel=x, yticks=y, yticklabels=[o.replace(", ", ",\n") for o in ORDERS] if a is ax[6] else [], xlim=(0, 1.05), ylim=(-.6, len(y) + .5)); a.grid(axis="y", alpha=.3); a.legend(fontsize=8.5, ncol=3, loc="upper center", columnspacing=.8, handletextpad=.1)
    # write figure 18
    F.save(fig, "fig18_convergence", CAPTION); f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# FUNCTION real_figure: figure 23, rounds against the pseudoinverse, and repeated cycles
def real_figure(R):
    # style; colors of the two starts
    import make_figures as F
    fig, ax = F.plt.subplots(1, 4, figsize=(18, 4.4), layout="constrained"); mean = lambda rows, i: np.array([[z[i] for z in r["track"]] for r in rows], float).mean(0)
    # a, b: decoder alone
    for a, d, i, t, l in ((ax[0], "random", 1, "a  Decoder alone, random patterns", "overlap before the sign"), (ax[1], "mnist", 2, "b  Decoder alone, MNIST", "cosine to the stored image")):
        for N, ls in ((100, "--"), (300, "-")):
            for n, c, name in (("A", "#d1661a", "5 usual rounds before"), ("B", "#1f5fa8", "encoder alone before")):
                # rounds as line, end point as cross at the right
                q = [r for r in R["rounds"] if r["data"] == d and r["N"] == N and r["first"] == n]; a.plot(mean(q, 0), mean(q, i), color=c, ls=ls, marker="o", ms=4, label=f"N = {N}, {name}"); a.plot(6000, np.mean([r["pinv"][i - 1] for r in q]), "x", color=c, ms=8, mew=2)
        # texts
        a.set(title=t, xlabel="round of the decoder (x: pseudoinverse)", ylabel=l, xscale="log", ylim=(0, 1.02)); a.legend(fontsize=8, loc="lower right")
    # c, d: cycles
    for a, i, t, l in ((ax[2], 1, "c  Repeated cycles: quality", "overlap before the sign"), (ax[3], 4, "d  Repeated cycles: states", "patterns with a new state")):
        for d, c in (("random", "#222222"), ("mnist", "#2e8b6f")):
            for N, ls in ((100, "--"), (300, "-")):
                # 1,000 rounds of the decoder in every cycle
                q = [r for r in R["cycles"] if r["data"] == d and r["N"] == N and r["decoder_rounds"] == 1000]; a.plot(mean(q, 0), mean(q, i), color=c, ls=ls, marker="o", ms=4, label=f"{'random patterns' if d == 'random' else 'MNIST'}, N = {N}")
        # texts
        a.set(title=t, xlabel="cycle", ylabel=l, ylim=(-.02, 1.02), xticks=range(1, 6)); a.legend(fontsize=8.5, loc="lower left" if i == 1 else "upper left")
    # write figure 23
    F.save(fig, "fig23_real_rounds", "Figure 23. Alternating training without the pseudoinverse. 18 labels, k = 3, N_H = 300, learning rate 0.1. (a, b) States fixed by a first phase, then only the decoder learns with the error rule. x: round; crosses: end point computed with the pseudoinverse. y: (a) overlap of the decoded pattern before the sign with the stored one, (b) cosine similarity of decoded and stored image, relative to the mean image. (c, d) Encoder alone for 100 rounds, then decoder alone for 1,000 rounds, repeated. x: cycle; y: (c) overlap, (d) fraction of patterns whose label set differs from the last cycle. Mean of 2 seeds."); f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# FUNCTION novel: Hopfield network with N stored patterns, 200 cues that were never stored
def novel(N, seed, Ns=816):
    # weights of the stored patterns, new random cues
    rng = np.random.default_rng(seed); S = rng.choice([-1., 1.], (N, Ns)); W = S.T @ S / Ns; np.fill_diagonal(W, 0); cue = rng.choice([-1., 1.], (200, Ns)); x = cue.copy()
    # same dynamics as in capacity.hopfield: 30 steps, one block of units after the other
    for _ in range(30):
        for u in np.array_split(rng.permutation(Ns), 16): x[:, u] = np.where(x @ W[:, u] >= 0, 1, -1)
    # changed features
    p = float((x != cue).mean()); return dict(N=N, seed=seed, wrong=p, info=float(info(p)))


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", nargs="?", default="run", choices=("run", "figure", "real", "real-figure")); p.add_argument("--seeds", type=int, default=2); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); a = p.parse_args(); f = HERE / "results/alternate.json"
    # only the figure
    if a.what == "figure": figure(json.loads(f.read_text())); raise SystemExit
    if a.what == "real-figure": real_figure(json.loads((HERE / "results/alternate_real.json").read_text())); raise SystemExit
    # stimuli of capacity.py
    def data(d, N, s): a.data = d; return patterns(a, N, 816 if d == "random" else 784, s)
    # digits of the MNIST training images; results
    lab = np.fromfile(f"{a.mnist}/train-labels-idx1-ubyte", np.uint8)[8:].astype(int); R = dict(novel=[], long=[], resume=[], sets=[], schedule=[])
    # training without the pseudoinverse
    if a.what == "real":
        R = dict(rounds=[], cycles=[])
        for s in range(a.seeds):
            for d in ("random", "mnist"):
                for N in (100, 300):
                    # same patterns for both tests
                    S = data(d, N, s).astype(float); R["rounds"] += [dict(seed=s, data=d, N=N, first=n, **rounds(S, s, n)) for n in "AB"]; R["cycles"] += [dict(seed=s, data=d, N=N, decoder_rounds=n, track=cycles(S, s, n)) for n in (300, 1000)]
                    (HERE / "results/alternate_real.json").write_text(json.dumps(R)); print(s, d, N, flush=True)
        raise SystemExit
    # attractor check
    print("attractors", {k: MeshCluster(Ns=1, NH=NH, NL=NL).check_attractors(k) for k in (1, 3)}, flush=True)
    # Hopfield control
    R["novel"] = [novel(N, s) for s in range(a.seeds) for N in (50, 100, 150, 200, 300, 500, 816)]
    for s in range(a.seeds):
        for N in (50, 100, 300):
            # random patterns
            S = data("random", N, s); X = S - S.mean(0)
            for k in (1, 3):
                # long training; alternation of states and weights
                R["long"].append(dict(N=N, k=k, seed=s, track=usual(net(S, s), S, k, (1, 3, 10, 30, 100, 300, 1000, 3000)))); R["sets"].append(dict(N=N, k=k, seed=s, track=sets(S, k, s)))
            for T1 in (5, 150):
                # converged point, then usual training
                m = net(S, s); [m.train_round_fast(S, 3) for _ in range(T1)]; g = m.assign(S, 3); decoder_end(m, X, m.g_to_h(g).astype(np.float64)); start = overlap(m, S, 3); R["resume"].append(dict(N=N, T1=T1, seed=s, start=start, track=usual(m, S, 3, (1, 3, 10, 30, 100, 300, 1000), g)))
        # orders of learning
        for d in ("random", "mnist"):
            for N in (100, 300):
                # same patterns for all orders
                S = data(d, N, s); y = lab[np.random.default_rng(500 + s).permutation(60000)[:N]] if d == "mnist" else None
                for o in ORDERS: m = schedule(o, S, s); r = dict(data=d, N=N, seed=s, order=o, **measure(m, S, m.assign(S, 3), 3, "", y)); R["schedule"].append(r); print({q: round(v, 2) if isinstance(v, float) else v for q, v in r.items()}, flush=True)
        # save after every seed
        f.write_text(json.dumps(R))
