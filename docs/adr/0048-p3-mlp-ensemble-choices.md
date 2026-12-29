# ADR 0048: P3 signal implementation choices (MLP ensemble, member C3)

- Status: Accepted (2026-12-29)
- Scope: choices made while building P3-04: `bt/signals/mlp.py`, section `mlp` of `config/members.yaml`, and the move of the training window and the promotion rule from `gbdt.py` to `bt/signals/members.py`.

## Decisions

1. **Settings are the spec's (04 s4.5, C3).** Hidden layers 64, 32, 16; SiLU; batch-norm; dropout 0.2; L1 of 1e-5 on the first layer's weights; Adam with rate 1e-3; one batch per date; loss = minus the Pearson correlation of output and ranked label on the date (`loss: mse` is the spec's alternative); early stopping on the mean daily rank IC of the validation window; 10 seeds averaged. The schema allows at most 3 hidden layers.
2. **Written on numpy, no deep-learning library.** The wheel of PyTorch on PyPI for Linux is the CUDA build with several gigabytes of dependencies, and the CPU-only index is not reachable from the build environment. The network has a few thousand to some ten thousand weights, so forward pass, backward pass and Adam are about 150 lines. The gradients of every parameter, through batch-norm and dropout and for both losses, match finite differences in the tests. If a larger network is ever wanted (spec: not in v1), replace this file.
3. **Order in a layer:** linear (no bias), batch-norm, SiLU, dropout. Prediction uses the running batch-norm statistics, so a name's output does not depend on which other names are passed with it.
4. **Seeds are averaged as ranks.** The correlation loss leaves the scale of the output free, so each network's output is rank-gaussed within its date before averaging; the average is rank-gaussed again for stage D.
5. **Same window, purge and leak checks as the trees** (`bt/signals/members.py`): validation = last 24 months of finished labels, training = labels complete before it, at least 7 years. `fit_mlp` raises `LeakageError` for a label finished after the refit date. The epoch kept is the one with the best validation rank IC; the network is not refitted on training plus validation.
6. **A date is a batch, so its weight is one number.** The month-end schedule gives that; weights that differ within a date are refused.
7. **Off until promoted.** The acceptance is T14, the same function as for the trees.

## Readings and assumptions (not confirmed by the user)

- At most 100 epochs, patience 10, batch-norm momentum 0.1: not in the spec, in config.
- Inputs are the columns the samples carry, today the factor scores. The `isna` flags and the technical features (spec 04 s4.5, s3.5) are not among them yet.

## Not met

- **The ticket's acceptance cannot be run**: it needs the optimiser (P3-10) and real data. The member is off.
- **No hyperparameter grid**, and so no PBO over it (P3-13). No monthly refit loop, no model storage.
- **Speed.** A batch of 600 names and 200 features takes about 4 ms on one thread here, so a refit on 18 years of month-end samples (about 860 dates) with 10 seeds and 30 epochs would be about 15 minutes; a monthly walk-forward over 10 years about 30 hours of one core. Seeds can run in parallel processes. Set `OPENBLAS_NUM_THREADS=1`: more threads were slower on batches of this size.

## Evidence

- `tests/unit/signals/test_mlp.py`: 14 tests on the synthetic market of the tree members (a linear, a U-shaped and an interaction payoff). Out-of-sample rank IC with 3 seeds and a learning rate of 0.005: 0.410, against 0.193 for the best linear fit. Labels shuffled within each date give no out-of-sample skill. Early stopping keeps the best epoch; the same seed gives the same weights (hash), and one, two and four BLAS threads gave the same hash on this machine (checked by hand, not a test); P20 and P21.
