# Summary of the project (state of 29 December 2026)

Short record of model, results and open decisions. Details, derivations and all figures: English Claude Doc "MESH scaffold for clustering". All numbers come from `results/`.

## Model

1. Scaffold of the MESH paper, fixed: `h = sgn(W_pg g)`, `g = Top_k(W_gp h)`. Every set of k labels is an attractor.
2. Encoder `h = sgn(W_ps s)` chooses the labels. Decoder `x_hat = W_sp h_g / N_H` returns a pattern.
3. Error rule: `e = (s - mean) - x_hat`, `W_sp += eta e h_g^T`, `W_ps += eta h_g e^T`. In a round all samples are assigned first, then learned one by one.
4. Three candidates for the mean input (`rule=`): Input-mean, Learn-mean, Balance. **Not decided.**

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
| Original MESH | Labels carry no meaning; a set returns its one stored image exactly. | `shared_features.py` |

## Against standard k-means (scikit-learn, 30 centers, read with the 3 nearest ones)

MNIST / Fashion-MNIST / Omniglot / dSprites:

- Agreement of labels with image similarity: ours .53 / .74 / .39 / .68, k-means .54 / .68 / .44 / .64.
- Training images explained: ours .45 / .67 / .35 / .63, k-means .30 / .56 / .18 / .53.
- New images explained: ours .28 / .56 / .10 / .56, k-means .29 / .55 / .16 / .52.

Tree data (10 x 10 x 10), only the leaves shown, 20 labels or centers. Own middle node returned at best: ours 41%, k-means 12%. Own large node: ours 87%, k-means 79%. With as many centers as nodes k-means is better at each level (10 centers: 100% of the large nodes; 100 centers: 95% of the middle nodes), but needs a new training per level.

## What is new?

- **Known before:** clustering with associative memories (Saha et al. 2023); prototypes from correlated patterns in Hopfield networks; moving through a hierarchy by changing the threshold (Tsodyks 1990); coarse to fine features by changing k in sparse autoencoders (Matryoshka SAE, Zaigrajew et al. 2025).
- **Possibly new:** a fixed scaffold whose states are chosen by the data instead of at random; one network that returns two levels of a hierarchy from its leaves by reading with another k, with every state an attractor; the instability of learning encoder and decoder from the same error when states share labels.
- **Main gap:** no comparison yet with a sparse autoencoder with top-k (same k, same number of labels), which is the closest known method.

## Open decisions

1. Adopt training in two phases? Tested: 5 usual rounds, then the decoder alone. Not adopted, not yet tested on hierarchical data and words.
2. Which candidate for the mean input?

## Withdrawn statements

- "Alternating training converges after one cycle": true only when the decoder is set to its end point with the pseudoinverse.
- "Ours generalizes less well than k-means": this was measured against an algorithm written by ourselves, which has been removed.
- "There is no cliff, so capacity is fine": the capacity is small, and total information shrinks.
- "The number of attractors grows linearly with N_H": mixed up scaffold states and stored patterns.
- Names of classes at different k (`word_levels.py`) used class information; it is naming, not clustering.
