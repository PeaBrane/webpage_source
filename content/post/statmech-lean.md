+++
title = "Four spins, two pairings, one answer"
description = "Toggle four bonds to see what a Potts spin measures. Then follow a Lean proof from cluster colors to an analytic lemma for the three-state CFT."
date = "2026-12-16T18:29:00-08:00"
tags = ["statistical-mechanics", "mathematics", "potts-model", "lean"]
math = true
+++

Put four spins at the corners of a square. If the top and bottom edges are open, the spins pair up horizontally. Open just one vertical edge as well. Now **both** pairings work, yet the spin measurement still gives **one**.

That small counting trap is one reason I started [StatMech in Lean](https://github.com/PeaBrane/statmech-lean), an open-source library for statistical mechanics.

<!--more-->

## Try the four bonds

Click either closed bond. Then close the top bond and try to predict what happens. The two pairing tests ask whether the respective endpoints are connected by **any** open path. The last row independently averages over every possible coloring of the clusters.

{{< potts-bonds >}}

Three open edges already connect the whole square, so both pairings hold. Closing the top edge after that leaves one isolated site. Its color is free to fluctuate, and the average drops to zero.

## Why colors detect connections

In the three-state Potts model a spin can have color \(0,1\) or \(2\). A useful way to sample the spins is to first draw random bonds according to the Fortuin–Kasteleyn (FK) model. Give each connected component one uniformly random color, independently of the others. Every vertex inherits its component’s color. This is the Edwards–Sokal coupling.

Write \(\omega=e^{2\pi i/3}\). A plus sign at a site of color \(c\) contributes \(\omega^c\). A minus sign contributes its conjugate. The little square averages the product

\[
  \omega^{c_x+c_y-c_z-c_w}.
\]

Suppose a cluster contains \(r\) plus signs and \(s\) minus signs. Averaging over just its color gives

\[
  \frac{1+\omega^{r-s}+\omega^{2(r-s)}}{3}.
\]

That is one when \(r-s\) is divisible by three and zero otherwise. **Each cluster has to pass this test separately.** The total charge on our square is always zero, even when all four sites are isolated.

With two signs of each kind, the only surviving arrangements are two opposite-sign pairs or a single cluster containing all four marks. The spin average therefore measures the probability of the **union** of the two pairing events. Adding their probabilities would count the all-connected event twice.

[The Lean statement](https://github.com/PeaBrane/statmech-lean/blob/main/StatMech/Potts/LowPoints.lean) uses a logical “or” between the pairings. Its proof works on any finite network. Marks can even coincide. The [general argument](https://github.com/PeaBrane/statmech-lean/blob/main/StatMech/Potts/Charges.lean) also works with other groups of colors. At four states, three distinct nontrivial signs on the Klein group pick out exactly the event that all three marks are connected.

## A different problem at a collision

The longer-term goal is to check the arguments behind the [three-state conformal field theory](/post/potts-three-state-cft/). One step asks how fast a function can decay when you move the spin positions along a complex line. A few values of the line parameter bring two spins to the same point. Those are the collisions.

After dividing out the expected pair powers, suppose the resulting nonnegative function \(u(z)\) is locally the length of a holomorphic vector away from finitely many collisions. Assume it stays bounded near each collision and is positive at some ordinary point. Can it satisfy \(u(z)\le K |z|^d\) at infinity for a negative \(d\)?

Without collisions the maximum principle says no. A positive maximum would occur somewhere finite. Project the vector onto its direction at that point. The resulting scalar holomorphic function attains its maximum modulus there, forcing the length to stay constant nearby. This makes the set of maxima both open and closed in the plane, which contradicts decay.

Here is my favorite step in the formalization. For a collision at \(a\), choose an integer \(m\) large enough that \(1+md<0\). Replace the function by

\[
  v(z)=|z-a|\,u(z)^m.
\]

Boundedness makes \(v\) tend to zero at \(a\), even if \(u\) has no specified limiting value there. And \(v\) still decays at infinity. Away from \(a\), a scalar function touching \(u\) from below in modulus gives one for \(v\) by taking its \(m\)-th power and multiplying by \(z-a\). At \(a\) the zero function does the job. Repeat until every collision is gone.

[Lean checks this argument](https://github.com/PeaBrane/statmech-lean/blob/main/StatMech/Analysis/Punctured.lean) without needing a choice of holomorphic branch through a collision.

## What is checked so far?

The finite cluster identities are proved in Lean. The [three-state criterion](https://github.com/PeaBrane/statmech-lean/blob/main/StatMech/CFT/ThreeState.lean) proves a ten-spin cutoff under its weight and growth assumptions, and a uniqueness implication for correlations. The missing bridge in Lean is to start with the actual model and derive the normalized functions, collision bounds and cancellations those arguments require. The full CFT identification remains outside this formalization.

I developed the proofs with AI assistance. The [examples](https://github.com/PeaBrane/statmech-lean/blob/main/Examples.lean) are a short place to start. The [build instructions](https://github.com/PeaBrane/statmech-lean#reproduce-the-checks) let you run the checks yourself.
