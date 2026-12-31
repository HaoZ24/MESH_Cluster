# Summary of the project (state of 31 December 2026)

Short record of model, results and open decisions. Details, derivations and all figures: English Claude Doc "MESH scaffold for clustering". All numbers come from `results/`.

## Model

1. Scaffold of the MESH paper, fixed: `h = sgn(W_pg g)`, `g = Top_k(W_gp h)`. Every set of k labels is an attractor.
2. Encoder `h = sgn(W_ps s)` chooses the labels. Decoder `x_hat = W_sp h_g / N_H` returns a pattern.
3. Error rule: `e = (s - mean) - x_hat`, `W_sp += eta e h_g^T`, `W_ps += eta h_g e^T`. In a round all samples are assigned first, then learned one by one.
4. Three candidates for the mean input (`rule=`): Input-mean, Learn-mean, Balance. **Not decided.**

## Goal and main result (31 December, `plasticity.py`, figures 27 to 29)

Goal (Hao): a memory with high capacity that keeps the similarity of correlated patterns; prototypes are read by changing k; above capacity there is no cliff, similar patterns merge into prototypes; no labels are ever given.

Rule that does this ("predict"), same for all labels:

    decoder  W_sp += eta (x - W_sp h / N_H) h^T
    encoder  W_ps += (eta_t / N_s) (h - W_ps x) x^T,   eta_t = eta / t (t = cycle)
    k alternates between 1 and 8 from round to round

x = s - mean(s) (candidate Input-mean), h = scaffold state chosen by the encoder. Every hidden unit learns to predict its own state. eta = 0.1, 30 labels, N_s = 784.

| Test (versions of 10 prototypes, 15% flipped, N_H = 2,000) | Predict rule | Rule used so far | MESH paper |
|---|---|---|---|
| 1,000 patterns, 100 cycles, k = 8: wrong features of the stored pattern | 2.2% | 14.6% | 0.6% |
| same, k = 1: features that differ from the prototype | 0.5% | 23% | 47% |
| 6,000 patterns, 60 cycles, k = 8: wrong features, exact cue | 15% | 15% | 46% (22% from the given state) |
| MNIST, 2,000 images: rank correlation of hidden and input similarity | .51 | .67 | .02 |

- Both ingredients are needed: with k = 8 only, k = 1 is 34 to 35% away from the prototype; with a constant rate 12%.
- Scaling: patterns with at most 5% error grow with N_H = 1,500 / 2,000 / 4,000: 967 / 1,076 / 2,075 (groups), 938 / 1,358 / 2,857 (random). MESH paper with the pattern as cue: 817 / 1,068 / 1,083, limited by N_s; from the given state about 1.26 N_H.
- With the best decoder (**pseudoinverse**) for our states: random patterns as MESH from the given state (N = 2 N_H: 15.4 against 15.9%); groups better (6.4 against 14.8%).
- The gap to this limit is decoder training time: N = N_H = 2,000, 60 cycles 8.2%, 300 cycles 2.8% (one seed).
- No cliff: for groups the error rises smoothly to 15%, the distance pattern-prototype, while the pattern read at k = 8 approaches the prototype (14.7% to 2.7%). 99.9% of the pairs that share a state belong to the same group. At N = 2 N_H most patterns (79%) still have their own state; there the move to the prototype comes mainly from the decoder.
- Weak point: noisy cues. 2% flipped features of the cue: 14.9% wrong at 1,000 patterns (MESH paper 37%), but at 200 to 300 patterns MESH paper is much better (0 against 11%).
- k = 2 to 7 are not trained and are not between pattern and prototype on MNIST. MNIST k = 1 gives cluster averages, some with the wrong digit.
- Without encoder learning exact cues also give exact patterns up to N_H, so recall from an exact cue alone does not show learning of the encoder; prototypes and noisy cues do.

## Results

| Question | Answer | Script |
|---|---|---|
| What does k do? | k = 1: prototypes. k = 3: labels are parts, the set of labels is the prototype. | `prototypes.py`, `shared_features.py` |
| Hierarchy | Training on low-level patterns only (k = 3) and reading with k = 1, 2, 3 returns the large, middle and low level of tree data. Weak for word vectors. | `level_data.py` |
| Capacity of the scaffold | The number of stable states does not grow with N_H. There is a critical N_H (k = 3: about 400) that hardly depends on the number of labels. | `capacity_loss.py` |
| Capacity for patterns, usual training | About 25 random patterns with N_H = 300 (MESH paper: 300). | `capacity.py` |
| Cliff | Error per pattern: Hopfield jumps from 0.4% to 33% between N = 100 and 200. Ours rises gradually, but from N = 25 on. From about N = 300 on ours is worse than the Hopfield network. | `alternate.py` |
| Does training converge? | k = 1: yes. k = 3: no, 13 to 30% of the patterns still change their state after 3,000 rounds. | `alternate.py` |
| Does alternating to convergence help? | Yes, if the decoder learns last: overlap 0.14 -> 0.79 to 0.82 (N = 300, 1,000 real rounds of the decoder; pseudoinverse: 0.82 to 0.85). One cycle would be enough only with an exactly converged decoder; with real rounds up to 28% of the patterns change their state in every further cycle, with little effect on the quality. | `alternate.py` |
| Shared label = shared feature? | Yes on MNIST, Fashion-MNIST, Omniglot and dSprites. **Not specific to MESH:** standard k-means, read with the 3 nearest centers, shows it at least as strongly. | `shared_features.py` |
| Published soft versions of k-means | None is better on every measure, nor is ours. See below. | `soft_kmeans.py` |
| Why does the decoder learn slowly? | States that share labels overlap, so some directions are learned very slowly. One pass of recursive least squares (same result as a slightly regularized **pseudoinverse**) replaces 1,000 rounds. A larger learning rate fails. | `memory_prototype.py` |
| Memory and prototypes in one network? | Not yet. Ours: with 30 or more versions per prototype only the prototype remains. MESH paper: only the memory. States with one group label and two individual labels, given by hand with the true groups, do both. | `memory_prototype.py` |
| Original MESH | Labels carry no meaning; a set returns its one stored image exactly. | `shared_features.py` |

## Against standard k-means (scikit-learn, 30 centers, read with the 3 nearest ones)

MNIST / Fashion-MNIST / Omniglot / dSprites:

- Agreement of labels with image similarity: ours .53 / .74 / .39 / .68, k-means .54 / .68 / .44 / .64.
- Training images explained: ours .45 / .67 / .35 / .63, k-means .30 / .56 / .18 / .53.
- New images explained: ours .28 / .56 / .10 / .56, k-means .29 / .55 / .16 / .52.

Tree data (10 x 10 x 10), only the leaves shown, 20 labels or centers. Own middle node returned at best: ours 41%, k-means 12%. Own large node: ours 87%, k-means 79%. With as many centers as nodes k-means is better at each level (10 centers: 100% of the large nodes; 100 centers: 95% of the middle nodes), but needs a new training per level.

## Against published soft and overlapping k-means (figures 24, 25)

30 centers, 1,000 training images, 3 seeds; MNIST / Fashion-MNIST / Omniglot / dSprites. k-means-C', OKM and NEO-K-Means are written after the papers, because there is no Python package; fuzzy c-means is scikit-fuzzy.

| Method | Labels reflect similarity | ARI | Training images explained | New images explained |
|---|---|---|---|---|
| Ours, k = 3 | .53 / .74 / .39 / .68 | .21 / .31 / .03 / .00 | .45 / .67 / .35 / .63 | .28 / .56 / .10 / .56 |
| k-means, 3 nearest | .54 / .68 / .44 / .64 | .26 / .35 / .03 / .01 | .30 / .56 / .18 / .53 | .29 / .55 / .16 / .52 |
| k-means-C', C' = 3 | .54 / .67 / .44 / .64 | .27 / .36 / .03 / .01 | .30 / .57 / .19 / .53 | .29 / .56 / .17 / .51 |
| OKM (2.3 to 3.7 labels) | .48 / .60 / .32 / .55 | .11 / .32 / .01 / .02 | .40 / .65 / .26 / .65 | .30 / .61 / .14 / .60 |
| NEO-K-Means (3 on average) | .40 / .54 / .29 / .42 | .35 / .37 / .04 / .02 | .24 / .53 / .10 / .49 | .22 / .52 / .08 / .46 |

- Soft k-means and k-means-C' become ordinary k-means here: with 784 features the learned variance is so small that one center gets all the weight (mean largest weight 1.00).
- Fuzzy c-means with the usual m = 2 fails: all centers move to the mean image. With m = 1.1 it is close to k-means, except on Omniglot.
- Only OKM uses combinations as our model does: a pattern is described by several centers together.

## Memory and prototypes at different k (figure 26)

Noisy versions (15% flipped) of 10 prototypes that are never shown, 30 labels, N_H = 2,000, k = 3. N = 30 / 100 / 300 / 1,000 stored patterns:

- Ours, different states per pattern: 1.00 / .29 / .05 / .02. Wrong features at k = 3: 0 / 13 / 15 / 15%. From 300 on the network returns the prototype, not the pattern, at k = 3.
- MESH paper: no wrong features at k = 3; at k = 1 34 to 47% differ from the prototype.
- States given by hand (1 group label + 2 individual labels, true groups used): no wrong features with all labels; with the group label switched on by hand 8 / 1 / 0.4 / 7% differ from the prototype. But top-1 finds the group label in only 33 to 67% of the patterns.
- So the limit is the choice of the states by the encoder, not the decoder: k = 3 has 4,060 states.
- Closest earlier work: Kang & Toyoizumi (arXiv:2302.04481; Nat Commun 2024, 10.1038/s41467-024-44877-0): one Hopfield-like network returns examples or concepts, depending on the threshold, because every memory is stored with a sparse and a dense code.

## What is new?

- **Known before:** clustering with associative memories (Saha et al. 2023); prototypes from correlated patterns in Hopfield networks; examples and concepts from one network at two thresholds (Kang & Toyoizumi 2023, 2024); moving through a hierarchy by changing the threshold (Tsodyks 1990); coarse to fine features by changing k in sparse autoencoders (Matryoshka SAE, Zaigrajew et al. 2025).
- **Possibly new:** a fixed scaffold whose states are chosen by the data instead of at random; one network that returns two levels of a hierarchy from its leaves by reading with another k, with every state an attractor; the instability of learning encoder and decoder from the same error when states share labels.
- **Main gap:** no comparison yet with a sparse autoencoder with top-k (same k, same number of labels), which is the closest known method.

## Open decisions

0. Decorrelated decoder rule (needs a second matrix N_H x N_H)? A rule that gives similar patterns different states while they share a label? Both are changes of the model.
1. Adopt training in two phases? Tested: 5 usual rounds, then the decoder alone. Not adopted, not yet tested on hierarchical data and words.
2. Which candidate for the mean input?

## Withdrawn statements

- "Alternating training converges after one cycle": true only when the decoder is set to its end point with the pseudoinverse.
- "Ours generalizes less well than k-means": this was measured against an algorithm written by ourselves, which has been removed.
- "There is no cliff, so capacity is fine": the capacity is small, and total information shrinks.
- "The number of attractors grows linearly with N_H": mixed up scaffold states and stored patterns.
- Names of classes at different k (`word_levels.py`) used class information; it is naming, not clustering.
