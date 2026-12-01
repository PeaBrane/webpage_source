+++
title = "Worst-case to average-case for module lattices, without the extended Riemann hypothesis"
date = "2026-11-30"
tags = ["lattices", "cryptography", "number-theory", "complexity"]
description = "A classical reduction from worst-case SIVP on module lattices over ℤ[x]/(x^N+1), in every rank, to Hermite-SVP on an explicit random distribution, with no ERH and no factoring oracle. The price is a polynomial loss."
ShowToc = true
+++

Lattice cryptography built on Ring-LWE and Module-LWE rests on structured lattices: ideal and module lattices over rings such as ℤ[x]/(x<sup>N</sup>+1). A natural question about them is whether a random lattice in the class is as hard as the hardest one, so that an algorithm that works on average would also work in the worst case. The known reductions of this kind inside the class all assumed something extra: a factoring oracle (Gentry), or the extended Riemann hypothesis (de Boer, Ducas, Pellet-Mary and Wesolowski for ideal lattices; de Boer, Page, Toma and Wesolowski for modules of a fixed rank), or GRH (de Boer, Bombar, Page and van Woerden). My new note removes the assumption.

**Read it:** [Zenodo, doi:10.5281/zenodo.24707497](https://doi.org/10.5281/zenodo.24707497) · [PDF](/files/pei-2026-erh-free-module-worst-to-average.pdf)

<!--more-->

**Status.** This is a preprint. It has not been peer reviewed.

## The result

Let N be a power of two, O = ℤ[x]/(x<sup>N</sup>+1), r ≥ 1 a module rank and n = rN. The note gives an explicit, efficiently samplable distribution W<sub>O,r</sub> of submodules of O<sup>r</sup> of finite index, and proves (Theorem 1):

> Given an oracle that solves Hermite-SVP±<sub>g</sub> on W<sub>O,r</sub> with success probability at least δ, a classical probabilistic algorithm finds, with probability at least 1 − 2<sup>−n</sup>, linearly independent vectors v<sub>1</sub>, …, v<sub>n</sub> in any module lattice M of rank r with ‖v<sub>i</sub>‖ ≤ γλ<sub>n</sub>(M), where γ = 720·nN·(50n<sup>4</sup>)<sup>1/r</sup>·g. It runs in expected time polynomial in the input and in 1/δ, and uses no factoring oracle and no unproved hypothesis.

Always γ ≤ 36000·n<sup>6</sup>·g. Every query has the same rank r as the input.

- **Ideal lattices (rank one).** To my knowledge this is the first classical worst-case to average-case reduction for ideal lattices of power-of-two cyclotomic fields that needs neither ERH nor factoring. Its loss is O(N<sup>6</sup>), against Õ(√N) under ERH (and a hypothesis on h<sup>+</sup>) in the CRYPTO 2020 reduction of de Boer, Ducas, Pellet-Mary and Wesolowski.
- **Modules of rank at least two.** The earlier reductions assume ERH or GRH and a fixed rank. Here the rank is arbitrary.
- **The distribution is the natural one.** After a tiny Gaussian perturbation (width 2<sup>−6n</sup>), a lattice drawn from W<sub>O,r</sub> is within statistical distance 2<sup>3−4n</sup> of the invariant measure on the space of all module lattices of rank r, over all Steinitz classes.

## Where the Riemann hypothesis used to enter

The earlier reductions randomize a worst-case lattice by a random walk: Hecke steps at random prime ideals of polynomially bounded norm. The walk has to mix on the space of lattices, and how fast it mixes is a statement about Hecke *L*-functions of the number field near s = 1. That is where ERH or GRH was assumed.

## How it is avoided

The note does not use a random walk. It follows the dimension-preserving reduction in paper 2 of Anthropic's formal-mathematics release (*Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP*) and transfers it to module lattices:

1. **Sum over all sublattices, not over a walk.** Instead of a few prime steps, take all submodules M′ ⊆ M in an index window, weighted by [M : M′]<sup>−r</sup>. An unfolding identity then gives the law of the query *exactly*, in terms of the lattice Hom<sub>O</sub>(Y, M) of O-linear maps from the query lattice Y into M.
2. **Lattice-point counting replaces spectral theory.** With the exact law in hand, Poisson summation on Hom<sub>O</sub>(Y, M) shows the query is close to invariant, once Hom<sub>O</sub>(Y, M) is smooth at the scale of the perturbation. That holds as soon as the randomizing submodules have index (poly n)<sup>n</sup>; in rank one, ideals of norm (poly N)<sup>N</sup>. This step is unconditional, and it is where the polynomial loss comes from: the ERH-based reductions get away with prime ideals of polynomial norm.
3. **Sampling without factoring.** What remains arithmetic is drawing M′ with probability exactly proportional to [M : M′]<sup>−r</sup>, over all submodules of all Steinitz classes. Kalai's method for generating random factored numbers, applied to prime ideals as in Gentry's thesis, does this without a factoring oracle.

The only analytic number theory left is in the running time: the Brun–Titchmarsh inequality and Stark's lemma on zeros of the Dedekind zeta function near s = 1 bound the acceptance rate of the sampler. Both are unconditional.

## What about the recent Lean proof of GRH?

The Lean development released on 20 November 2026 (see my [reading guide](/post/riemann-hypothesis-lean-roadmap/)) claims the Riemann hypothesis and GRH for Dirichlet *L*-functions, and has not been independently checked. Even if it is correct, its statement is about Dirichlet *L*-functions, while the random-walk reductions need ERH for Hecke *L*-functions of the number field, including characters of infinite order, which that statement does not cover. The result here does not depend on either.

## Open questions

- **The loss.** O(N<sup>6</sup>) against Õ(√N) under ERH. Can the unconditional loss be brought down?
- **Other rings.** The note treats power-of-two cyclotomics, the case used in practice. General number fields need different bounds on the residue of the zeta function.
- **The average case that matters.** Hermite-SVP on random module lattices is not the same as Module-LWE. Connecting the two without hypotheses would be the real prize.

## References

- K. de Boer, L. Ducas, A. Pellet-Mary, B. Wesolowski, *Random self-reducibility of ideal-SVP via Arakelov random walks*, CRYPTO 2020, [doi:10.1007/978-3-030-56880-1_9](https://doi.org/10.1007/978-3-030-56880-1_9).
- K. de Boer, A. Page, R. Toma, B. Wesolowski, *Average hardness of SIVP for module lattices of fixed rank*, [arXiv:2511.13659](https://arxiv.org/abs/2511.13659) (2025).
- K. de Boer, M. Bombar, A. Page, W. van Woerden, *Average-case hardness of lattice problems in special genera of fixed rank*, Cryptology ePrint Archive 2026/2411.
- Anthropic, *Approximate search SVP reduces to SIS and SIVP and, quantumly, to LWE and GapSVP*, formal-mathematics release, lattices paper 2 (2026), [PDF](https://github.com/anthropics/formal-math/blob/487d55985d80f85f6b749248c513ec43eae38336/lattices/papers/02-search-svp-to-sis-and-lwe.pdf).
- C. Gentry, *A Fully Homomorphic Encryption Scheme*, PhD thesis, Stanford (2009), [PDF](https://crypto.stanford.edu/craig/craig-thesis.pdf).
- A. Kalai, *Generating random factored numbers, easily*, J. Cryptology 16 (2003), [doi:10.1007/s00145-003-0051-5](https://doi.org/10.1007/s00145-003-0051-5).
- A. Langlois, D. Stehlé, *Worst-case to average-case reductions for module lattices*, Des. Codes Cryptogr. 75 (2015), [doi:10.1007/s10623-014-9938-4](https://doi.org/10.1007/s10623-014-9938-4).
- V. Lyubashevsky, C. Peikert, O. Regev, *On ideal lattices and learning with errors over rings*, J. ACM 60 (2013), [doi:10.1145/2535925](https://doi.org/10.1145/2535925).
