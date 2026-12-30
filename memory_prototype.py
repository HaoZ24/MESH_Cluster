"""Two questions about the decoder.

  speed    Why does the decoder learn slowly, and which conceptually reasonable change helps? States fixed after 5 usual rounds.
             usual       error rule, learning rate 0.1
             full step   the same rule with learning rate 1: every pattern is corrected completely when it is shown
             decorrelated  recursive least squares: the hidden state is replaced by the part that is not yet explained by earlier
                         patterns. After one pass this gives the same result as the (slightly regularized) PSEUDOINVERSE.
  joint    Encoder and decoder together, with a faster decoder.
  scales   Can one network return the stored pattern itself at large k and the prototype at k = 1? Exemplars of 10 prototypes; the prototypes are never shown.

    python memory_prototype.py check
    python memory_prototype.py run --mnist path/to/MNIST/raw
    python memory_prototype.py given       # states given by hand, uses the true groups; run it after "run"
    python memory_prototype.py figure      # figure 26
"""
# command line, files
import argparse, json
# arrays
import numpy as np
# the model, attractor check, earlier experiments
from mesh_core import MeshCluster, unit
from verify import HERE, check, load_mnist
from capacity import given_states
from alternate import net, states, decoder_end


# FUNCTION error_rounds: error rule for the decoder with fixed states H; exact block form of one pattern after the other
def error_rounds(m, X, H, rounds, eta, block=250):
    # all rounds, new random order every time
    for _ in range(rounds):
        order = m.order.permutation(len(X))
        for a in range(0, len(X), block):
            # errors, each one after the updates of the earlier patterns; only the decoder changes
            i = order[a:a + block]; h = H[i]; e = np.linalg.solve(np.eye(len(i)) + eta * np.tril(h @ h.T / m.NH, -1), X[i] - h @ m.Wsp.T / m.NH); m.Wsp += eta * (e.T @ h)


# FUNCTION decorrelated_pass: every pattern once. For one pattern: v = P h, change = N_H e v^T / (1 + h.v), P -= v v^T / (1 + h.v)
def decorrelated_pass(m, X, H, ridge=1e-3, block=250):
    # P: inverse correlation of the hidden units, starts as a multiple of the identity; |h|^2 = N_H, so ridge is relative to one pattern
    P = np.eye(m.NH) / (ridge * m.NH); order = m.order.permutation(len(X))
    for a in range(0, len(X), block):
        # a block at once gives the same result as one pattern after the other
        i = order[a:a + block]; h = H[i]; V = P @ h.T; K = np.linalg.solve(np.eye(len(i)) + h @ V, V.T); m.Wsp += m.NH * (X[i] - h @ m.Wsp.T / m.NH).T @ K; P -= V @ K


# FUNCTION left_over: squared difference between the decoded patterns and the best possible ones, relative to the squared size of the patterns
def left_over(m, X, H, best): return float(((H @ m.Wsp.T / m.NH - best) ** 2).sum() / (X ** 2).sum())


# FUNCTION speed: decoder alone with the different rules
def speed(S, seed, k=3, marks=(1, 3, 10, 30, 100, 300, 1000)):
    # states after 5 usual rounds; best possible decoder for them
    def start(): m = net(S, seed); [m.train_round_fast(S, k) for _ in range(5)]; return m
    m = start(); X = S - m.s_mean; H = states(m, S, k); decoder_end(m, X, H); best = H @ m.Wsp.T / m.NH
    # eigenvalues of the overlaps between the states: a direction with eigenvalue v needs about 1 / (eta v) rounds
    v = np.linalg.eigvalsh(H @ H.T / m.NH); v = v[v > 1e-8]; out = dict(eigen=[float(np.quantile(v, q)) for q in (0, .1, .5, .9, 1)], states=len(np.unique(H, axis=0)), possible=1 - float(((X - best) ** 2).sum() / (X ** 2).sum()), rules={})
    # error rule with two learning rates
    for name, eta in (("usual", .1), ("full step", 1.)):
        m = start(); done = 0; t = []
        for n in marks: error_rounds(m, X, H, n - done, eta); done = n; t.append([n, left_over(m, X, H, best)])
        out["rules"][name] = t
    # one pass with decorrelation
    m = start(); decorrelated_pass(m, X, H); out["rules"]["decorrelated"] = [[1, left_over(m, X, H, best)]]; return out


# FUNCTION joint: encoder and decoder learn together from the same error, each with its own learning rate
def joint(S, seed, fast, slow, rounds=150, k=3, block=250):
    # exact block form; with fast = slow = 0.1 this is the usual training
    m = net(S, seed); X = S - m.s_mean
    for _ in range(rounds):
        g = m.assign(S, k); G = m.g_to_h(g).astype(float); order = m.order.permutation(len(S))
        for a in range(0, len(S), block):
            i = order[a:a + block]; h = G[i]; e = np.linalg.solve(np.eye(len(i)) + fast * np.tril(h @ h.T / m.NH, -1), X[i] - h @ m.Wsp.T / m.NH); m.Wsp += fast * (e.T @ h); m.Wps += slow * (h.T @ e)
    # explained part, patterns that still change their state
    new = m.assign(S, k); H = m.g_to_h(new); return dict(explained=float(1 - ((X - H @ m.Wsp.T / m.NH) ** 2).sum() / (X ** 2).sum()), moving=float((new != g).any(1).mean()), states=len(np.unique(new, axis=0)))


# FUNCTION exemplars: count noisy versions of each of 10 random prototypes, and as many new ones
def exemplars(count, seed, flip=.15, C=10, Ns=784):
    rng = np.random.default_rng(900 + seed); P = rng.choice([-1., 1.], (C, Ns)); y = np.repeat(np.arange(C), count); noisy = lambda: P[y] * np.where(rng.random((len(y), Ns)) < flip, -1, 1); return P, noisy(), noisy(), y


# FUNCTION scales: one way of learning, one number of exemplars
def scales(way, count, seed, k, NL=30, NH=2000):
    # data; network, attractor check
    P, S, new, y = exemplars(count, seed); m = MeshCluster(NH=NH, NL=NL, seed=seed, rule="input-mean"); check(m, k); m.s_mean = S.mean(0); X = S - m.s_mean
    if way == "MESH paper":
        # states given at random, both directions by pseudoinverse
        g = given_states(NL, k, len(S), np.random.default_rng(1000 + seed)); H = m.g_to_h(g).astype(float); m.Wps = H.T @ np.linalg.pinv(X.T, rcond=1e-6); m.Wsp = NH * X.T @ np.linalg.pinv(H.T, rcond=1e-6)
    else:
        # usual training; second way: 5 rounds, then the decoder alone in one decorrelated pass
        [m.train_round_fast(S, k) for _ in range(120 if way == "usual" else 5)]
        if way != "usual": decorrelated_pass(m, X, m.g_to_h(m.assign(S, k)).astype(float))
    # which of all stored patterns and prototypes is closest to the decoded pattern?
    every = np.vstack([unit(S - m.s_mean), unit(P - m.s_mean)]); out = dict(states=len(np.unique(m.assign(S, k), axis=0)) / len(S))
    for who, Z in (("stored", S), ("new", new)):
        for r in range(1, k + 1):
            # labels, decoded pattern
            g = m.assign(Z, r); d = m.decode(g); a = (unit(d) @ every.T).argmax(1); bits = np.where(d + m.s_mean >= 0, 1, -1)
            # itself, own prototype, features that differ from the cue and from the prototype
            out[f"{who} k={r}"] = dict(itself=float((a == np.arange(len(S))).mean()), prototype=float((a == len(S) + y).mean()), wrong_itself=float((bits != Z).mean()), wrong_prototype=float((bits != P[y]).mean()))
    return out


# FUNCTION given: can the scaffold and the decoder do both at all? states given by hand, WITH the true groups: label 1 = group, the others = individual
def given(count, seed, k=3, NL=30, NH=2000):
    # data, network; the first 10 labels are group labels, the others are drawn without repetition within a group
    P, S, _, y = exemplars(count, seed); m = MeshCluster(NH=NH, NL=NL, seed=seed, rule="input-mean"); check(m, k); m.s_mean = S.mean(0); X = S - m.s_mean; rng = np.random.default_rng(1000 + seed); g = np.zeros((len(S), NL), np.float32); g[np.arange(len(S)), y] = 1
    for c in range(10): g[y == c, 10:] = given_states(NL - 10, k - 1, count, rng)
    # encoder by pseudoinverse, decoder in one decorrelated pass
    H = m.g_to_h(g).astype(float); m.Wps = H.T @ np.linalg.pinv(X.T, rcond=1e-6); decorrelated_pass(m, X, H); every = np.vstack([unit(X), unit(P - m.s_mean)]); bits = lambda d: np.where(d + m.s_mean >= 0, 1, -1)
    # whole state; only the group label (switched on by hand); does the network choose the group label by itself at k = 1?
    d = m.decode(m.assign(S, k)); one = m.decode(np.eye(NL, dtype=np.float32)[y]); return dict(itself=float(((unit(d) @ every.T).argmax(1) == np.arange(len(S))).mean()), wrong_itself=float((bits(d) != S).mean()), prototype=float(((unit(one) @ every.T).argmax(1) == len(S) + y).mean()), wrong_prototype=float((bits(one) != P[y]).mean()), chosen=float((m.assign(S, 1).argmax(1) == y).mean()))


# FUNCTION figure: figure 26
def figure(R):
    # colors of the rules and of the ways to store
    import make_figures as F
    fig, ax = F.plt.subplots(2, 3, figsize=(16, 8.6), layout="constrained"); ax = ax.flat; rule = {"usual": ("#1f5fa8", "o"), "full step": ("#c9a227", "^"), "decorrelated": ("#b03060", "*")}
    # a, b: decoder alone
    for a, d, t in ((ax[0], "random 300", "a  Decoder alone, 300 random patterns"), (ax[1], "MNIST 300", "b  Decoder alone, 300 MNIST images")):
        for r, (c, k) in rule.items(): v = np.mean([q["rules"][r] for q in R["speed"][d]], 0); a.plot(v[:, 0], np.maximum(v[:, 1], 1e-4), color=c, marker=k, ms=11 if k == "*" else 6, label={"usual": "usual, rate 0.1", "full step": "rate 1", "decorrelated": "decorrelated, one pass"}[r])
        a.set(title=t, xscale="log", yscale="log", ylim=(7e-5, 1.5), xlabel="rounds", ylabel="error left to the best decoder"); a.legend(fontsize=9)
    # c: joint training
    J = (("0.1 | 0.1", "both 0.1 (usual)", "#1f5fa8"), ("0.1 | 0.01", "encoder 0.01", "#7fb0dd"), ("1.0 | 0.1", "decoder 1", "#c9a227"))
    for n, (q, l, c) in enumerate(J):
        for i, d in enumerate(("random 100", "random 300", "MNIST 300")): v = [z["explained"] for z in R["joint"][f"{d} | {q}"]]; ax[2].bar(i + .27 * (n - 1), np.mean(v), .25, color=c, label=l if i == 0 else None); ax[2].plot([i + .27 * (n - 1)] * 3, v, "k.", ms=4)
    ax[2].axhline(0, color="k", lw=.6); ax[2].set(title="c  Encoder and decoder together, 150 rounds", xticks=range(3), xticklabels=["random 100", "random 300", "MNIST 300"], ylabel="patterns explained"); ax[2].legend(fontsize=9)
    # d to f: memory and prototype for the ways of storing, k = 3
    N = [30, 100, 300, 1000]; W = (("usual", "ours, usual training", "#1f5fa8", "o"), ("usual 5, then decorrelated decoder", "ours, 5 rounds, then decorrelated decoder", "#b03060", "*"), ("MESH paper", "MESH paper", "#222222", "s"))
    for w, l, c, k in W:
        v = [R["scales"][f"{w} | 3 | {n // 10}"] for n in N]; o = dict(color=c, marker=k, ms=11 if k == "*" else 6, label=l)
        ax[3].plot(N, [np.mean([z["states"] for z in q]) for q in v], **o); ax[4].plot(N, [np.mean([z["stored k=3"]["wrong_itself"] for z in q]) for q in v], **o); ax[5].plot(N, [np.mean([z["stored k=1"]["wrong_prototype"] for z in q]) for q in v], **o)
    v = [R["given"][str(n // 10)] for n in N]; o = dict(color="#2f8f6b", marker="D", ls="--", ms=6, label="states given: 1 group + 2 individual labels"); ax[3].plot(N, [1] * 4, **o); ax[4].plot(N, [np.mean([z["wrong_itself"] for z in q]) for q in v], **o); ax[5].plot(N, [np.mean([z["wrong_prototype"] for z in q]) for q in v], **o)
    # an exemplar differs from its prototype in 15% of the features
    [a.axhline(.15, color="#999999", lw=1, ls=":") for a in (ax[4], ax[5])]; [a.set(xscale="log", xlabel="stored patterns (10 groups)", xticks=N, xticklabels=N, title=t, ylabel=y, ylim=(-.02, u)) for a, t, y, u in ((ax[3], "d  Does every pattern have its own state?", "different states / patterns", 1.08), (ax[4], "e  Memory: read with all 3 labels", "features that differ from the stored pattern", .52), (ax[5], "f  Prototype: read with 1 label", "features that differ from the prototype", .52))]; [a.minorticks_off() for a in ax[3:]]
    ax[4].legend(fontsize=9, loc="upper left"); F.save(fig, "fig26_memory_prototype", "Figure 26. Decoder learning, and memory together with prototypes. (a, b) Decoder alone, states fixed after 5 usual rounds; N_H = 300, 18 labels, k = 3. x: rounds; y: squared difference between the decoded patterns and those of the best possible decoder, relative to the squared size of the patterns (values below 0.0001 drawn at 0.0001). Decorrelated: recursive least squares, equivalent to a slightly regularized pseudoinverse. (c) Both weight matrices learn together from the same error, with different learning rates; y: part of the squared size of the patterns that the decoded patterns explain; dots: seeds. (d to f) Patterns are noisy versions (15% of the features flipped) of 10 random prototypes that are never shown; N_H = 2,000, 30 labels, k = 3. x: number of stored patterns. (d) y: number of different states divided by the number of patterns. (e) y: features of the pattern decoded from all 3 labels that differ from the stored pattern. (f) y: features of the pattern decoded from one label that differ from the prototype. Dotted: 15%, the distance between a pattern and its prototype. 'States given': test of principle that uses the true groups; in (f) the group label is switched on by hand. Mean of 3 seeds."); g = HERE / "figures/captions.json"; g.write_text(json.dumps({**json.loads(g.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # options
    p = argparse.ArgumentParser(); p.add_argument("what", choices=("check", "run", "given", "figure")); p.add_argument("--mnist", default=str(HERE / "data/MNIST/raw")); o = p.parse_args(); f = HERE / "results/memory_prototype.json"
    # random patterns
    rand = lambda n, s: np.random.default_rng(40 + s).choice([-1., 1.], (n, 784))
    if o.what == "check":
        # block form against one pattern after the other, and against the regularized pseudoinverse
        S = rand(60, 0); m = net(S, 0); X = S - m.s_mean; H = states(m, S, 3); W0 = m.Wsp.copy(); order = np.random.default_rng(77).permutation(60); decorrelated_pass(m, X, H, block=20); W = W0.copy(); P = np.eye(300) / .3
        for i in order: h = H[i]; v = P @ h; W += 300 * np.outer(X[i] - W @ h / 300, v) / (1 + h @ v); P -= np.outer(v, v) / (1 + h @ v)
        R = W0 + 300 * (X - H @ W0.T / 300).T @ np.linalg.solve(H @ H.T + .3 * np.eye(60), H); print("block against single patterns:", np.abs(m.Wsp - W).max(), "| against regularized pseudoinverse:", np.abs(m.Wsp - R).max())
        # joint with equal rates against the usual training
        a = joint(S, 0, .1, .1, 20); m = net(S, 0); [m.train_round_fast(S, 3) for _ in range(20)]; print("joint against usual training:", abs(a["explained"] - float(1 - ((X - states(m, S, 3) @ m.Wsp.T / 300) ** 2).sum() / (X ** 2).sum())))
    if o.what == "given":
        # states given by hand, added to the saved results
        R = json.loads(f.read_text()); R["given"] = {c: [given(c, s) for s in range(3)] for c in (3, 10, 30, 100)}; f.write_text(json.dumps(R)); [print("given", 10 * c, {q: round(float(np.mean([z[q] for z in v])), 3) for q in v[0]}) for c, v in R["given"].items()]
    if o.what == "figure": figure(json.loads(f.read_text()))
    if o.what == "run":
        # speed and joint training: random patterns and digits
        D = load_mnist(o.mnist)[0]; sets = {"random 100": lambda s: rand(100, s), "random 300": lambda s: rand(300, s), "MNIST 300": lambda s: D[np.random.default_rng(s).permutation(len(D))[:300]].astype(float)}; R = dict(speed={}, joint={}, scales={})
        for n, get in sets.items():
            R["speed"][n] = v = [speed(get(s), s) for s in range(3)]; print(n, "eigenvalues", np.round(np.mean([q["eigen"] for q in v], 0), 3), "states", [q["states"] for q in v], "possible", round(np.mean([q["possible"] for q in v]), 3))
            for r in v[0]["rules"]: print("   ", r.ljust(14), [(a[0], round(float(np.mean([q["rules"][r][i][1] for q in v])), 4)) for i, a in enumerate(v[0]["rules"][r])], flush=True)
            for fast, slow in ((.1, .1), (1., .1), (1., 1.), (.1, .01), (1., .01)): R["joint"][f"{n} | {fast} | {slow}"] = v = [joint(get(s), s, fast, slow) for s in range(3)]; print("    decoder", fast, "encoder", slow, {q: round(float(np.mean([z[q] for z in v])), 3) for q in v[0]}, flush=True)
        # memory and prototypes
        for k in (3, 5):
            for way in ("usual", "usual 5, then decorrelated decoder", "MESH paper"):
                for c in (3, 10, 30, 100):
                    R["scales"][f"{way} | {k} | {c}"] = v = [scales(way, c, s, k) for s in range(3)]; print("==", way, "k", k, "N", 10 * c, "distinct states", round(np.mean([z["states"] for z in v]), 2))
                    for q in v[0]:
                        if q != "states": print("     ", q, {u: round(float(np.mean([z[q][u] for z in v])), 3) for u in v[0][q]}, flush=True)
        f.write_text(json.dumps(R))
