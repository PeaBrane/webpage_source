+++
title = "What two FK-Ising connections tell you about a third"
description = "A matrix inequality links different shapes of a four-point connection in critical FK-Ising. Try the three-site test, then see where the positivity comes from."
date = "2026-12-16T12:25:00-08:00"
tags = ["statistical-mechanics", "mathematics", "percolation", "ising"]
math = true
+++

Suppose two measurements of a four-point correlation both give 0.9. Could a third give 0.1? In the setup below, the third has to be at least **0.62**. The surprise is that the measurements use different sets of points.

[Read the paper · PDF, 8 pages](/files/pei-2026-fk-ising-pairing.pdf) · [Math Phys Corner](/publications/#fk-ising-pairing)

<!--more-->

*A positive kernel for four-point FK-Ising connectivities*, by Yan Ru Pei. Preprint, December 2026.

## Fix two points and move the other two

In the planar FK-Ising model, open bonds join neighboring sites into random clusters. Pick two sites \(a,b\) and keep them fixed. Now pick \(x,y\). Ask for \(a,b\) to belong to one cluster and \(x,y\) to belong together in **a different cluster**. If all four are connected, the experiment scores zero.

To compare different shapes, divide the probability of that exact pairing by the product of the two ordinary connection probabilities. Take the critical scaling limit and call the answer \(K(x,y)\). A value of 0.9 means the pairing occurs 90% as often as that product would suggest.

Now choose three moving sites \(x,y,z\). Measure \(u=K(x,y)\), \(v=K(x,z)\) and \(w=K(y,z)\), each time with the same fixed \(a,b\). The paper proves that you can think of these three numbers as the pairwise inner products of three unit vectors. Their Gram matrix has nonnegative determinant, so

\[
 (w-uv)^2\le (1-u^2)(1-v^2).
\]

When the first two values are equal to \(s\), the lower bound on the third becomes \(\max(0,2s^2-1)\).

{{< pairing-bound >}}

This is a necessary test. A triple that passes it might still fail other constraints imposed by the geometry.

## Where the vectors come from

Reveal the entire cluster through \(a\), given that it contains \(b\). The remaining graph can have an intricate boundary, but the law on it is especially simple. It is FK-Ising with a free boundary along the edges of the hole.

That turns the question into a comparison between two spin correlations. How much does the hole reduce the correlation of \(x,y\) compared with the full plane? For a fixed complementary domain, a classical inequality of Grunsky lets us write the negative logarithm of this ratio as a squared distance. Exponentiating its negative gives a Gaussian kernel. Averaging those kernels over the possible first clusters preserves positivity.

The delicate part is a corridor that gets thinner as the lattice gets finer. Two sites can stay connected on every lattice and land in different regions in the limit. The proof grows the deleted region one vertex at a time and stops when the hyperbolic distance between the sites reaches a large threshold. At that point we still control the domain, and the correlation is already small.

## Why isolate one pairing?

The usual four-spin correlation adds the three possible pairings and the event that all four points are connected. That sum hides how the individual terms change with shape. This inequality applies to one term on its own. It gives a concrete way to test a proposed formula before trying to reconstruct the entire function.

The last section of the paper gives another consequence. Put the two fixed points at zero and infinity, then use log-distance and angle for the moving pair. The Fourier weights are nonnegative, and their large-frequency tails are governed by the three-point connectivity constant.
