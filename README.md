# hypercancel

Chris Blaschke (Ax0s) · Preprint, not peer reviewed · [Paper (PDF)](paper/hypercancel-methods.pdf) · [All versions on Zenodo](https://doi.org/10.5281/zenodo.24771025) · [All our research](https://github.com/chrisblaschke/research)

Can you measure the joint effect of three settings if you can randomize only one at a time? In the example below, a hidden workload makes the effect look negative in ordinary logs. Combining those logs with three single-setting experiments recovers the positive effect. The calculation needs a list of the ways the hidden workload can distort the estimate and weights that cancel each one.

The Python package also includes tools for checking hidden causes, choosing which triples to measure and splitting a network while keeping strongly interacting groups together. Use the four tools separately: each has its own assumptions.

## Results

### Install and try it

From a checkout with [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer:

```sh
uv sync --locked
uv run --locked python verify/demo.py
```

The [four runnable examples](verify/demo.py) show the inputs and calls. In the signed experiment, the passive estimate is about −0.49 and the combined estimate is about +0.24, against a known value of +0.25.

For a small network example, start `uv run python` and paste the following. Each group is a bit mask with one bit per vertex. The first vertex must stay inside the split and the last outside:

```python
from hypercancel import solve_pinned_hypercut

edges = {0b0011: 3, 0b0110: 2, 0b1110: 4, 0b1001: 1}
shore, cost = solve_pinned_hypercut(edges, 4, 0b0001, 0b1000)
print(cost)  # 4
```

### 0. [Audit a routed table](src/hypercancel/stage0_arity.py)

`audit_two_receiver_table(counts)` takes an `(input, switch, receiver_1, receiver_2)` table with a binary switch. A population statistic above 1 rules out the [routed model](https://github.com/chrisblaschke/causal-latent-hyperedges) in which each hidden cause of the input reaches at most one receiver. This assumes no direct input-to-receiver arrow or shared input–switch cause. A binary input cannot separate the models. For `calibrated_two_read_score`, use two readings on the same record with distinct known rates across symbols. Given the input, use fresh readings independent of each other and of the decoded downstream symbol.

### 1. [Choose triples to measure](src/hypercancel/stage1_screening.py)

`select_basis_panel` greedily chooses an initial panel. `propagate_hyperedge_scores` uses measured triples to score unseen partners. `plan_round2_adaptive_risk` chooses what to measure next. Ranking unmeasured triples and finding hits on a fixed budget are different goals. When training a ranker, build each fold's features without its held-out outcomes.

### 2. [Estimate an interaction](src/hypercancel/stage2_cancellation.py)

`estimate_signed_cancellation` combines regime samples using signed weights. Supply a target, all relevant alias differences (which settings differ between the target and a confounded term), and global outcome bounds. Randomized settings need fresh, independent fair assignments. Use the uniform reference law or exact joint density ratios to it.

Optional proxy controls require a stable pre-treatment measurement and an independent pilot. The implementation fits both control families together by weighted ridge regression. Empirical Bernstein intervals require independent evaluation rows and valid global outcome and density-ratio bounds. Normal and Welch intervals are nominal.

### 3. [Certify a split](src/hypercancel/stage3_modularize.py)

`solve_pinned_hypercut` finds an exact minimum for nonnegative integer or `Fraction` weights and disjoint pins. `certify_box_optimality` computes worst-case regret over supplied weight intervals. `verify_zonotope_certificate` checks a sparse certificate without an optimizer. The builder needs a full normalized submodular table and may fail: it uses a bounded numerical search with exact checks for small instances.

A three-vertex edge of weight $w$ can be replaced by three pairs of weight $w/2$ without changing any cut. For nonnegative weights, `seven_cut_rank4_contrast` measures the weight of edges meeting all four blocks of a partition. A positive value certifies an edge of size at least four; zero for one partition does not rule one out.

## What this paper does not claim

Passing the table check does not prove compatibility. Sample scores and bootstrap intervals are not population certificates. The audit does not determine how many settings to randomize. Screening does not establish causation. The fitted controls need not minimize variance, and separate confidence intervals do not guarantee simultaneous coverage of all cut weights.

## Verify

On Linux with Bash and [uv](https://docs.astral.sh/uv/), run from the root:

```sh
bash verify/run_all.sh
```

Allow a few seconds plus downloads. The runner installs a wheel and locked dependencies in a temporary Python 3.11 environment and runs [five tests](tests/test_all_stages.py) and four synthetic demos on CPU under `python -O`. It does not reproduce the paper's biological or software benchmarks or prove the general results.

## Build the paper

With [Tectonic](https://tectonic-typesetting.github.io/) installed, run from the root. The bibliography is included.

```sh
(cd paper && tectonic hypercancel-methods.tex)
```

## Known corrections

**Version 1.0.0, abstract and Theorem 1.** Parts (1) and (2) characterize when two families of proxy controls preserve unbiasedness: active-only controls and common alias controls. They do not cover **all** bounded controls. For instance, in the three-setting design with weights $(-1/2,1/2,1/2,1/2)$ on the baseline and the three experiments, subtract $X_1X_2$ when setting 1 is randomized, $-X_1X_2$ when setting 2 is randomized, and zero otherwise. The shifts cancel, although the control varies by regime and is in neither family.

The last sentence of part (3) overstates the cost of fitting the two families separately. Adding the separate fits remains unbiased. Its variance is never lower than the joint projection’s, but can be **equal** (for example, with a zero outcome). Section 4.2 reports cases where it is larger.

**Section 2.1, two readings.** The score uses the decoded symbol $S=T_B$, the output of the selected receiver. Independence between readings alone does not suffice. Given input $A$, let the two readings be independent of each other and of $S$, each with success probability $\theta_A$. Their sum $H$ then satisfies $\mathbb E[w_S(H)]=\mathbb E[(\theta_A-\theta_S)^2]$. The [companion paper](https://github.com/chrisblaschke/causal-latent-hyperedges), Theorem 16, uses fresh noise.

**Abstract, §1 and §2.1, “signal floor.”** Here $r$ is the maximum number of receivers reached by any hidden cause of the input. Disregard the sharp $r/m$ claim and the two-receiver rate $1/2+\Theta(1/n)$ as stated. The paper does not define the quantity or prove those rates. For a uniform input on $n$ symbols and an independent uniform switch, equation (3) of the companion paper gives an asymptotic upper bound of $(m-1)/m$ on the probability that all $m$ receivers hit their targets. This equals $r/m$ only for reach $r=m-1$. The table audit and calibrated score do not require the claimed rates.

**Proposition 2, credit.** Part (1) uses the standard worst-case scenario for interval min–max regret ([Candia-Véjar, Álvarez-Miranda and Maculan, Proposition 2.1](https://doi.org/10.1051/ro/2011111)). In part (3), the triangle replacement and its failure at rank four are due to Ihler, Wagner and Wagner (1993; see [Veldt et al.](https://arxiv.org/abs/2001.02817)). For related cut-function identities see [Grishuhin](https://doi.org/10.1007/BF02122680).

**References.** The correct titles are [4] [*Polynomial-time hypergraph CUT-query certificates and an integrality dichotomy*](https://github.com/chrisblaschke/hypergraph-cut-certificates), [5] [*Uniform spanning trees of expanders and complete graphs versus nonnegative probabilistic circuits*](https://github.com/chrisblaschke/expander-spanning-trees) and [7] Kuzmin et al., [*Exploring whole-genome duplicate gene retention with complex genetic interaction analysis*](https://doi.org/10.1126/science.aaz5667). Section 3.2 lacks a reference for “Yang et al. 2021.” The source of the 208,620 oxide rows has not been confirmed.

## Versions

- 2026-12-03 · [1.0.0](https://doi.org/10.5281/zenodo.24771026) · Initial Python package, methods preprint, tests and demos.

## Cite

Use [CITATION.cff](CITATION.cff) to cite the archived package and methods preprint.

## License and AI disclosure

[MIT](LICENSE) for the code; [CC BY 4.0](paper/LICENSE) for the paper. AI systems helped develop proofs, write code, check results and draft the manuscript. The work has not undergone human peer review. Chris Blaschke takes full responsibility for it.
