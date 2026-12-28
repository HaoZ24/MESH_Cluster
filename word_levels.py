"""Can different k store words of different levels? High-level words at small k, ordinary words at large k.

171 nouns (k = 3), the names of their 12 middle classes (k = 2) and of their 3 large classes (k = 1). Candidate Input-mean.
  "names alone"   the names are trained as patterns of their own, each level with its own k
  "same k"        the same, but everything with k = 3 (control)
  "paired"        when a word is active, the decoder also learns the name of its middle class for the 2 strongest labels
                  and the name of its large class for the strongest label; this uses the known class of the word
  "shuffled"      as "paired", but the classes are given to the wrong words (control)
One fifth of the words is never trained and used as new words.

    python word_levels.py
"""
# files
import json
# arrays
import numpy as np
# the experiments' folder, and the model
from verify import HERE, check
from mesh_core import MeshCluster, word_codes, unit


# FUNCTION learn_decoder: error rule for the decoder only; X: patterns, H: their states
def learn_decoder(m, X, H):
    # one pattern after the other, in random order
    for i in m.order.permutation(len(X)):
        # error of the present readout, then the usual update
        e = X[i] - m.Wsp @ H[i] / m.NH; m.Wsp += m.eta * np.outer(e, H[i])


# FUNCTION run: train one condition and measure what every k returns
def run(condition, s, rounds=120, NL=20):
    # words, names, class numbers
    z = np.load(HERE / "words_data.npz"); names = list(z["category_names"]); W, Q = [v.astype(float) for v in word_codes(z["vec"], z["category_vec"], seed=s)]
    # middle class 0-11 and large class 12-14 of every word
    mid = np.array([names.index(v) for v in z["middle"]]); big = np.array([names.index(v) for v in z["large"]])
    # one fifth of the words is kept as new words
    new = np.random.default_rng(s).permutation(len(W)) < len(W) // 5; T = W[~new]
    # model, attractor check, mean input of the trained words
    m = MeshCluster(NL=NL, seed=s, rule="input-mean"); check(m, 3); m.s_mean = T.mean(0)
    # classes used for pairing; wrong ones in the control
    order = np.random.default_rng(100 + s).permutation(len(T)) if condition == "shuffled" else np.arange(len(T)); pm, pb = mid[~new][order], big[~new][order]
    # first k = 1, 2, 3 for the words, as in the other experiments; then the levels together
    for t in range(rounds):
        # words: k rises to 3 in the first half and stays there
        k = min(1 + 3 * t // (rounds // 2), 3); m.train_round_fast(T, k)
        # names as patterns of their own
        if condition in ("names alone", "same k"):
            # each level with its own k, or all with k = 3
            m.train_round_fast(Q[:12], 2 if condition == "names alone" else 3); m.train_round_fast(Q[12:], 1 if condition == "names alone" else 3)
        # names attached to the states of the words at k = 2 and k = 1
        if condition in ("paired", "shuffled"):
            # name of the middle class, then name of the large class
            learn_decoder(m, Q[pm] - m.s_mean, m.g_to_h(m.assign(T, 2)).astype(float)); learn_decoder(m, Q[pb] - m.s_mean, m.g_to_h(m.assign(T, 1)).astype(float))
    # all 186 words that can be the answer
    vocab = unit(np.vstack([W, Q]) - m.s_mean); n = len(W); out = {}; answer = lambda d: (unit(d) @ vocab.T).argmax(1)
    # codes of the single labels: directions that span everything the k = 1 readout can use
    B = np.linalg.qr(np.sign(m.Wpg).astype(float))[0]
    # trained and new words as cues
    for who, sel in (("trained", ~new), ("new", new)):
        # every readout
        for k in (1, 2, 3):
            # state; its part inside the space of the single codes, and the rest that belongs to this set of labels only
            h = m.g_to_h(m.assign(W[sel], k)).astype(float); inside = h @ B @ B.T
            # read all of it, or one part
            for part, v in (("", h), (" | single-code part", inside), (" | rest", h - inside)):
                # nothing is left over for k = 1
                if part == " | rest" and k == 1: continue
                # decoded pattern, nearest word, similarity to the word and to the names
                d = v @ m.Wsp.T / m.NH; a = answer(d); u = unit(d)
                # fractions of answers that are the word itself, its middle name, its large name; and the similarities
                out[f"{who} | k={k}{part}"] = dict(word=float((a == np.where(sel)[0]).mean()), middle_name=float((a == n + mid[sel]).mean()), large_name=float((a == n + big[sel]).mean()),
                    cos=[float((u * vocab[i]).sum(1).mean()) for i in (np.where(sel)[0], n + mid[sel], n + big[sel])], share=float((v ** 2).sum() / (h ** 2).sum()))
    # the names themselves as cues, each at its own k
    for k, i in ((2, np.arange(12)), (1, np.arange(12, 15))) if condition != "same k" else ((3, np.arange(12)), (3, np.arange(12, 15))):
        # does the network return the name?
        a = answer(m.decode(m.assign(Q[i], k))); out[f"names {'middle' if len(i) == 12 else 'large'}"] = dict(itself=float((a == n + i).mean()))
    # all measures
    return out


# FUNCTION figure: figure 15
def figure(R):
    # helpers of the other figures; the three possible answers with their colors
    import make_figures as F
    fig, ax = F.plt.subplots(2, 4, figsize=(15, 6.8), layout="constrained", sharey="row"); ANS = (("word", "the word itself", "#c9a227"), ("middle_name", "name of its middle class", "#7a4fa3"), ("large_name", "name of its large class", "#222222"))
    # FUNCTION bars: grouped bars, mean over the seeds with lowest and highest value; groups: (label, condition, key)
    def bars(c, groups):
        # one group after the other
        for i, (_, cond, key) in enumerate(groups):
            # three answers side by side
            for j, (q, l, col) in enumerate(ANS): v = [r[key][q] for r in R[cond]]; c.bar(i + (j - 1) * .27, np.mean(v), .25, color=col, label=l if i == 0 else None); c.plot([i + (j - 1) * .27] * 2, [min(v), max(v)], color="#888888", lw=1)
        # texts
        c.set_xticks(range(len(groups))); c.set_xticklabels([g[0] for g in groups], fontsize=9); c.set_ylim(0, 1)
    # upper row: what does each readout return?
    for i, (cond, who, t) in enumerate((("words only", "trained", "No names learned"), ("paired", "trained", "Names learned at k = 1 and 2"), ("paired", "new", "The same, new words"), ("shuffled", "new", "Names given to wrong words, new words"))): bars(ax[0, i], [(f"k = {k}", cond, f"{who} | k={k}") for k in (1, 2, 3)]); ax[0, i].set_title(f"{F.ABC[i]}  {t}")
    # lower row: which part of the k = 3 state holds what?
    for i, (cond, who, t) in enumerate((("words only", "trained", "No names learned, read at k = 3"), ("paired", "trained", "Names learned, read at k = 3"), ("paired", "new", "The same, new words"), ("names alone", "new", "Names trained as separate patterns, new words"))): bars(ax[1, i], [("whole\nstate", cond, f"{who} | k=3"), ("part made of\nsingle-label codes", cond, f"{who} | k=3 | single-code part"), ("rest: this set\nof labels only", cond, f"{who} | k=3 | rest")]); ax[1, i].set_title(f"{F.ABC[4 + i]}  {t}")
    # y texts and legend
    ax[0, 0].set_ylabel("fraction of words"); ax[1, 0].set_ylabel("fraction of words"); ax[0, 0].legend(fontsize=8.5)
    # write figure 15
    F.save(fig, "fig15_levels_in_k", "Figure 15. Different k hold words of different levels. Data: 171 nouns, 12 middle classes, 3 large classes; one fifth of the nouns is not trained (new words). Candidate Input-mean, 20 labels, N_H = 2000. The nouns are trained with k = 3. In the middle panels the decoder also learns, for the strongest label of each noun (k = 1), the name of its large class, and for its two strongest labels (k = 2) the name of its middle class. A noun is given as cue. y: fraction of nouns for which the decoded pattern is closest, among all 186 words, to the noun itself, to the name of its middle class, or to the name of its large class. (a-d) x: number of labels used for reading. (d) Control: during training the names were attached to randomly chosen nouns. (e-h) Read at k = 3 from the whole scaffold state, from its part inside the space spanned by the 20 single-label codes, or from the rest. (h) The names were trained as patterns of their own (large at k = 1, middle at k = 2), without being told which nouns belong to them. Mean of 3 seeds; lines: lowest and highest seed.")
    # keep the caption with the others
    f = HERE / "figures/captions.json"; f.write_text(json.dumps({**json.loads(f.read_text()), **F.CAP}, indent=1, ensure_ascii=False))


# run from the command line
if __name__ == "__main__":
    # results of all conditions
    R = {}
    # "words only" is the reference without any name
    for c in ("words only", "names alone", "same k", "paired", "shuffled"):
        # three seeds
        R[c] = [run(c, s) for s in range(3)]; print("==", c)
        # mean over the seeds
        for q in R[c][0]: print("  ", q.ljust(36), {v: np.round(np.mean([r[q][v] for r in R[c]], 0), 2).tolist() for v in R[c][0][q]}, flush=True)
    # keep them
    (HERE / "results/word_levels.json").write_text(json.dumps(R))
    # figure 15
    figure(R)
