"""
word_relations.py - why does a coarse readout not return category words such as "food"?

    python word_relations.py en_core_web_md-3.7.1-py3-none-any.whl wordnet.zip

Part 1 (no network): how is a category word related to the words below it, in spaCy word vectors?
    Categories are all WordNet nouns with 8 to 1000 words below them; every word is used in its first noun sense.
Part 2 (network): the same model, but the word vectors are replaced by lists of WordNet features, in which a
    category word has only the features that all its members share. This is a check by construction: the hierarchy
    is put into the codes on purpose, to see whether the model can return category words at all.
Numbers are printed and written to results/word_relations.json.
"""
# json output, reading of zip files, command line
import io, json, sys, zipfile
# arrays
import numpy as np
# readers for the spaCy tables
from make_words import read_key2row, word_hash
# the three candidate models, word codes and measures
from mesh_core import *

# training with k = 1, then 2, then 3, as in verify.py
GROW = [(1, 40), (2, 40), (3, 40)]


# FUNCTION load_sources: read word vectors and WordNet
#   returns: vector table, word -> row, word -> first noun sense, sense -> more general senses, word -> corpus count
def load_sources(whl, wn):
    # open the spaCy package; helper that finds a file in it
    z = zipfile.ZipFile(whl); find = lambda e: next(n for n in z.namelist() if n.endswith("/vocab/" + e))
    # vector table and the table "hash of a word -> row"
    V, rows = np.load(io.BytesIO(z.read(find("vectors")))), read_key2row(z.read(find("key2row")))
    # open WordNet; helper that reads one file as lines
    w = zipfile.ZipFile(wn); text = lambda f: w.read("wordnet/" + f).decode("latin-1").splitlines()
    # word -> its first (most frequent) noun sense
    first = {}
    # one line per word; lines that start with a blank are the licence text
    for l in text("index.noun"):
        # field 3 is the number of link types; the senses follow after them
        if not l.startswith(" "): f = l.split(); first[f[0]] = f[6 + int(f[3])]
    # sense -> list of more general senses
    up = {}
    # one line per sense
    for l in text("data.noun"):
        # skip the licence text
        if l.startswith(" "): continue
        # position q of the number of links
        f = l.split("|")[0].split(); q = 4 + 2 * int(f[3], 16)
        # keep the links marked "@" (is a kind of) and "@i" (is an instance of)
        up[f[0]] = [f[q + 2 + 4 * i] for i in range(int(f[q])) if f[q + 1 + 4 * i] in ("@", "@i")]
    # word -> how often its first noun sense occurs in WordNet's tagged corpus
    count = {}
    # one line per sense
    for l in text("cntlist.rev"):
        # "%1:" marks nouns; num is the number of the sense
        key, num, c = l.split()[:3]
        # keep the first sense only
        if "%1:" in key and num == "1": count[key.split("%")[0]] = int(c)
    # all five tables
    return V, rows, first, up, count


# FUNCTION steps_up: every more general sense of s with the smallest number of steps to it (s itself: 0)
def steps_up(s, up):
    # start with the sense itself
    d, todo = {s: 0}, [s]
    # breadth-first search upwards
    while todo:
        # next sense
        t = todo.pop(0)
        # its direct generalisations
        for u in up.get(t, []):
            # the first visit gives the smallest number of steps
            if u not in d: d[u] = d[t] + 1; todo.append(u)
    # dictionary sense -> steps
    return d


# FUNCTION relations: part 1, geometry of category words and members in the word vectors
def relations(V, rows, first, up, count):
    # own random generator for the comparison words
    rng = np.random.default_rng(0)
    # nouns written as one word, seen in the corpus in their first sense, with a vector; most frequent first
    cand = sorted((x for x in first if x.isalpha() and len(x) > 2 and count.get(x, 0) >= 1 and rows.get(word_hash(x), -1) >= 0), key=lambda x: -count[x])
    # rows already used, and the vocabulary
    used, voc = set(), []
    # spaCy gives rare words the vector of another word; keep each vector once, for the most frequent word
    for x in cand:
        # row of this word
        r = rows[word_hash(x)]
        # new and not empty
        if r not in used and np.linalg.norm(V[r]) > 0: used.add(r); voc.append(x)
    # vectors with length 1, mean over the vocabulary removed, length 1 again (as in word_codes)
    U = unit(np.array([V[rows[word_hash(x)]] for x in voc], float)); U = unit(U - U.mean(0)); n = len(voc)
    # position of every word; its more general senses with the number of steps
    pos = {x: i for i, x in enumerate(voc)}; anc = [steps_up(first[x], up) for x in voc]
    # sense -> the word used for it (the most frequent word whose first sense it is)
    word_of = {}
    # voc is sorted by frequency, so the first entry wins
    for x in voc: word_of.setdefault(first[x], x)
    # categories: name, sense, positions of the words below it
    cats = [(x, s, np.array([i for i, a in enumerate(anc) if a.get(s, 0) > 0])) for s, x in word_of.items()]
    # large enough for a mean, and smaller than a third of the vocabulary
    cats = [c for c in cats if 8 <= len(c[2]) <= 1000]
    # position and vector of the category words; class means with length 1
    ci = np.array([pos[c[0]] for c in cats]); Q = U[ci]; M = unit(np.array([U[c[2]].mean(0) for c in cats])); C = len(cats)
    # member table: categories x words
    B = np.zeros((C, n), bool)
    # fill it
    for j, c in enumerate(cats): B[j, c[2]] = True
    # FUNCTION rank_of: position of the category word when all words are sorted by similarity to P
    def rank_of(P):
        # similarity of every prediction to every word
        S = P @ U.T
        # 1 = the category word is the closest of all words
        return (S > S[np.arange(C), ci][:, None]).sum(1) + 1
    # FUNCTION summary: median rank and share of categories within the closest 10
    def summary(r): return dict(median_rank=float(np.median(r)), top10=float((r <= 10).mean()))
    # results, starting with the sizes
    out = dict(vocabulary=n, categories=C)
    # ---- question 1: does the category word lie at the centre of its members?
    r = rank_of(M); out["category word at class mean"] = summary(r); out["ranks"] = r.tolist()
    # the same for a typical member: rank of a random member at the mean of the OTHER members
    rm = []
    # one member per category
    for j, c in enumerate(cats):
        # random member; mean of the others
        i = rng.choice(c[2]); o = c[2][c[2] != i]; s = U @ U[o].mean(0)
        # its rank, not counting the members that made the mean
        rm.append((np.delete(s, o) > s[i]).sum() + 1)
    # same without its fellow members for the category word, to make the two ranks comparable
    rq = [(np.delete(U @ M[j], c[2]) > M[j] @ Q[j]).sum() + 1 for j, c in enumerate(cats)]
    # both ranks count only words outside the class
    out["outside words closer to the class mean than"] = {"the category word": summary(np.array(rq)), "a left-out member": summary(np.array(rm))}
    # ---- question 2: is the relation similarity? mean cosine for four kinds of pairs
    cos = []
    # one row per category
    for j, c in enumerate(cats):
        # 300 words outside the class, without the category word
        m = c[2]; o = rng.choice(np.setdiff1d(np.arange(n), np.append(m, ci[j])), 300); G = U[m] @ U[m].T
        # member-member, category word-member, category word-outside word, member-outside word
        cos.append([(G.sum() - len(m)) / (len(m) * (len(m) - 1)), (U[m] @ Q[j]).mean(), (U[o] @ Q[j]).mean(), (U[m] @ U[o].T).mean()])
    # averages over the categories
    out["mean cosine"] = dict(zip(("member and member", "category word and member", "category word and outside word", "member and outside word"), np.mean(cos, 0).tolist()))
    # how often is a member closer to its category word than an outside word is? 0.5 = chance
    out["member closer to category word than outside word"] = float(np.mean([((U[c[2]] @ Q[j])[:, None] > (U[~B[j]] @ Q[j])[None]).mean() for j, c in enumerate(cats)]))
    # similarity to the category NAME and to the class MEAN, by the number of steps between word and category
    D = {}
    # every word and every category above it
    where = {c[1]: j for j, c in enumerate(cats)}
    # go through the vocabulary
    for i, a in enumerate(anc):
        # all more general senses that are categories here
        for s, d in a.items():
            # leave out the word itself
            if d > 0 and s in where:
                # mean of the other members
                j = where[s]; o = U[cats[j][2]].sum(0) - U[i]
                # 7 stands for 7 or more steps
                D.setdefault(min(d, 7), []).append((U[i] @ Q[j], U[i] @ o / np.linalg.norm(o)))
    # averages per number of steps
    out["steps up"] = {str(d): dict(pairs=len(D[d]), to_name=float(np.mean(D[d], 0)[0]), to_mean=float(np.mean(D[d], 0)[1])) for d in sorted(D)}
    # ---- question 3: what else is in the vector of a category word?
    # categories without a common member with category j; only these are used to predict j
    free = [np.flatnonzero(~(B[:, c[2]].any(1)) & (np.arange(C) != j)) for j, c in enumerate(cats)]
    # part of each category word that does not point to its class mean
    R = Q - (Q * M).sum(1)[:, None] * M
    # shared direction, estimated from the unrelated categories, made orthogonal to the own class mean
    A = np.array([R[f].mean(0) for f in free]); A = unit(A - (A * M).sum(1)[:, None] * M)
    # share of the squared length along the class mean, along the shared direction, and the rest
    p1, p2 = (Q * M).sum(1) ** 2, (Q * A).sum(1) ** 2
    # averages over the categories
    out["share of the category word"] = {"along its class mean": float(p1.mean()), "along the direction shared by category words": float(p2.mean()), "neither": float((1 - p1 - p2).mean())}
    # is the shared direction a sign of generality? chance 0.5
    out["category word lies further along the shared direction than its member"] = float(np.mean([(Q[j] @ A[j] > U[c[2]] @ A[j]).mean() for j, c in enumerate(cats)]))
    # comparison: is the category word simply the more frequent one?
    freq = np.array([count[x] for x in voc]); out["category word is more frequent than its member"] = float(np.mean([(freq[ci[j]] > freq[c[2]]).mean() for j, c in enumerate(cats)]))
    # the same shared-direction test only for pairs in which the category word is the LESS frequent one
    less = [(Q[j] @ A[j] > U[m] @ A[j]).mean() for j, c in enumerate(cats) for m in [c[2][freq[c[2]] > freq[ci[j]]]] if len(m)]
    # above 0.5 means that the direction is more than a frequency effect
    out["... when the category word is the less frequent one"] = float(np.mean(less))
    # ---- question 4: can the category word be predicted from its class mean by a rule learned on unrelated categories?
    P = np.array([M[j] + (Q[f] - M[f]).mean(0) for j, f in enumerate(free)]); out["class mean + average shift of unrelated categories"] = summary(rank_of(unit(P)))
    # linear map from class mean to category word, ridge regression with penalty 1
    P = np.array([M[j] @ np.linalg.solve(M[f].T @ M[f] + np.eye(U.shape[1]), M[f].T @ Q[f]) for j, f in enumerate(free)]); out["linear map learned on unrelated categories"] = summary(rank_of(unit(P)))
    # examples: closest words to a category word and to its class mean
    ex = {}
    # five well-known categories
    for x in ("food", "animal", "fruit", "bird", "furniture"):
        # only if the word is a category here
        for j, c in enumerate(cats):
            # closest eight words, without the word itself
            if c[0] == x: ex[x] = dict(rank=int(r[j]), members=len(c[2]), near_word=[voc[i] for i in np.argsort(-(U @ Q[j]))[1:9]], near_mean=[voc[i] for i in np.argsort(-(U @ M[j]))[:8]])
    # results of part 1
    out["examples"] = ex; return out


# FUNCTION feature_words: replace word vectors by WordNet features
#   a word has one feature for every sense above it and one for itself, so "food" has only what all foods share
def feature_words(z, first, up):
    # all words, the 15 category words last; WordNet writes some class names differently
    alias = {"fruit": "edible_fruit", "pastry": "baked_goods", "vehicle": "motor_vehicle", "instrument": "musical_instrument"}
    # sense of every word
    senses = [first[x] for x in z["words"]] + [first[alias.get(x, x)] for x in z["category_names"]]
    # features of every word
    sets = [set(steps_up(s, up)) for s in senses]; names = sorted(set().union(*sets))
    # 0/1 table: words x features
    F = np.array([[f in s for f in names] for s in sets], float); n = len(z["words"])
    # ordinary words, category words
    return F[:n], F[n:]


# FUNCTION network_test: part 2, are category words returned when the codes contain the hierarchy?
def network_test(z, F, FQ, seeds=3):
    # class numbers of the words
    names = list(z["category_names"]); n = len(F); mid = np.array([names.index(q) for q in z["middle"]]); large = np.array([names.index(q) for q in z["large"]]); out = {}
    # word vectors (as before) and WordNet features
    for source, (v, q) in {"word vectors": (z["vec"], z["category_vec"]), "WordNet features": (F, FQ)}.items():
        # one projection per seed
        for s in range(seeds):
            # codes of the words and of the category words
            W, Qc = word_codes(v, q, seed=s); x, xq = unit(W - W.mean(0)), unit(Qc - W.mean(0)); both = np.vstack([x, xq])
            # rank of each category name at its true class mean, without a network
            rk = [int((both @ m > xq[j] @ m).sum() + 1) for j in range(15) for m in [unit(x[(mid if j < 12 else large) == j].mean(0)[None])[0]]]
            # store it
            out.setdefault(f"{source} | true class means", []).append(dict(rank_middle=float(np.median(rk[:12])), rank_large=float(np.median(rk[12:]))))
            # the same ranks one by one, and the word closest to the true mean of each large class
            out[f"{source} | true class means"][-1]["ranks"] = rk
            # names of all 186 words, category words in capitals
            label = list(z["words"]) + [q.upper() for q in names]
            # closest three words for animal, food, artifact
            out[f"{source} | true class means"][-1]["closest"] = [[label[i] for i in np.argsort(-(both @ x[large == j].mean(0)))[:3]] for j in (12, 13, 14)]
            # the three candidate models
            for rule in ("input-mean", "learn-mean", "balance"):
                # attractor check; the category words are never trained
                m = MeshCluster(seed=s, rule=rule); assert min(m.check_attractors(k) for k in (1, 2, 3)) > .98; m.fit(W, GROW)
                # read with different k
                for k in (1, 2, 3):
                    # closest of all 186 words to the decoded pattern
                    near = (unit(m.decode(m.assign(W, k))) @ both.T).argmax(1)
                    # is it the own middle, the own large, or another category word?
                    out.setdefault(f"{source} | {rule} | read k={k}", []).append(dict(own_middle=float((near == n + mid).mean()), own_large=float((near == n + large).mean()),
                                   # a category word that is neither of the two
                                   other_category=float(((near >= n) & (near != n + mid) & (near != n + large)).mean())))
    # one list of rows per condition
    return out


# run from the command line
if __name__ == "__main__":
    # read the sources
    V, rows, first, up, count = load_sources(sys.argv[1], sys.argv[2])
    # part 1
    out = dict(relations=relations(V, rows, first, up, count))
    # print it without the long list of ranks
    for k, v in out["relations"].items(): print(k, "" if k == "ranks" else v, flush=True)
    # part 2
    z = np.load("words_data.npz"); out["network"] = network_test(z, *feature_words(z, first, up))
    # averages over the seeds
    for k, v in out["network"].items(): print(k, {q: round(float(np.mean([r[q] for r in v])), 3) for q in v[0] if np.isscalar(v[0][q])}, flush=True)
    # single ranks for the first seed
    for s in ("word vectors", "WordNet features"): print(s, dict(zip(z["category_names"], out["network"][f"{s} | true class means"][0]["ranks"])), out["network"][f"{s} | true class means"][0]["closest"])
    # store everything
    json.dump(out, open("results/word_relations.json", "w"))
