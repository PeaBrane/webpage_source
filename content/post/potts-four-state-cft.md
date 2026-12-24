+++
title = "Why the fourth root of two appears in the four-state Potts model"
date = "2026-12-16T09:00:07-08:00"
tags = ["statistical-mechanics","mathematics","potts-model","conformal-field-theory"]
description = "A proof walkthrough from colouring clusters to a mixed three-point constant and the c = 1 orbifold. The key is to bring four spins together in two different ways."
ShowToc = true
math = true
+++

Label the four Potts colours by the four possible outcomes of two coin tosses. Call the signs of the two tosses X and Y, and their product Z. At any single site, XYZ is always 1. What does the average of XYZ look like when we measure the three signs at three different points?

[Read the paper (PDF, version 2, 44 pages)](/files/pei-2026-potts-four-state-cft.pdf)

<!--more-->

Here is a particularly simple experiment. Put the points at the corners of an equilateral triangle of side one. Take the critical square-lattice scaling limit and normalize each spin so that its two-point correlation at unit distance is one. The answer for the mixed three-point correlation is

\[
 K=\sqrt[4]{2}.
\]

The unnormalized signs on the lattice take values \(\pm1\). The continuum normalization rescales them, which is why \(K\) can exceed one.

Chen and Xia's formula gives correlations involving any number of copies of a *single* sign. All three signs obey that formula. The challenge is to find out how they behave together. In my proof, the way to compute the three-point constant is to introduce a **fourth point**.

The proof uses one result from recent preprints of other authors that are not yet refereed, the convergence of the square-lattice cluster loops to the conformal loop ensemble CLE₄. [Averous, Duminil-Copin, He, Lammers and Manolescu](https://arxiv.org/abs/2610.08507) prove it in bounded domains, and [Hansen and Manolescu](https://arxiv.org/abs/2611.00425) carry it to the whole plane. The proof also uses my own earlier preprints, which are not refereed either. The correlations of a single spin were found first by [Chen and Xia](https://arxiv.org/abs/2605.31374).

Five days after the first version of this paper, [Chen, Xia and Zhou](https://arxiv.org/abs/2612.35178) proved the same three-point constant and an algebraic form of the four-point function below by a different method, together with the probability that four points lie in one cluster and some mixed correlations of more points. Their proof rests in part on the same work on the height function.

## A subtraction that counts clusters

First we need a way to compare \(X\) and \(Y\). In the random-cluster representation, give each cluster an independent uniform colour. Every mark on that cluster inherits the same two coin tosses.

Consider a cluster containing marks 1 and 3. If both marks ask for \(X\), their product is \(X^2=1\). If one asks for \(X\) and the other for \(Y\), their product is \(XY=Z\), which averages to zero. For a cluster to contribute, both coin signs must occur an even number of times after we substitute \(Z=XY\).

For the original three marks \(X,Y,Z\), this rule is especially simple. All three marks must lie in one cluster. Every other partition leaves an isolated mark with mean zero. So the three-point correlation, before rescaling, is a connection probability. This will tell us which square root to take at the end.

We can now subtract the correlation \(X_1X_2Y_3Y_4\) from \(X_1X_2X_3X_4\) by hand.

<figure class="math-figure">
  <a href="/img/post/potts/cluster-colours.svg" target="_blank" rel="noopener">
    <img src="/img/post/potts/cluster-colours.svg" width="720" height="492" loading="lazy" decoding="async" alt="All four marks connected and the pairing 12 with 34 contribute to both correlations. Pairings 13 with 24 and 14 with 23 contribute only to XXXX.">
  </a>
  <figcaption>Lines group marks belonging to the same cluster. The entries are averages over colours for that fixed partition. A singleton mark gives zero in both columns, so those rows are omitted.</figcaption>
</figure>

Only the bottom two rows survive. Now put marks 1 and 2 very close together, and do the same for 3 and 4 a fixed distance away. **Each surviving row needs two distinct clusters to make the long trip between the pairs.** This turns a question about correlations into one about the probability of several crossings of an annulus.

## Why the three signs share a field

Take two copies of the same sign \(A\) at separation \(r\) about a centre \(z\). For simplicity put them on a horizontal line. Normalize their product and remove its constant part. The quantity to look at is

\[
 E_A(r)=\sqrt{\frac{2}{r}}\,
 \left[r^{1/4}A(z+r/2)A(z-r/2)-1\right].
\]

The powers of \(r\) come from the one-sign formula. The two-point correlation is \(r^{-1/4}\), and after normalization the first nonconstant term is of order \(\sqrt r\). The formula shows that \(E_A(r)\) has a limit as a state.

Could \(X\) and \(Y\) give two different states with identical individual statistics? We can test this directly. Reflect the pair across a circle, as in the [three-state proof](/post/potts-three-state-cft/), and expand the squared length of the difference. By symmetry this gives twice the subtraction in the diagram, with the pair normalizations included. The [crossing estimate](/files/pei-2026-potts-four-state-cft.pdf#page=9) gives

\[
 \lVert E_X(r)-E_Y(r)\rVert^2
 \le C r^{2b-1},\qquad \tfrac12<b<1.
\]

The important number is the threshold \(1/2\). Crossing it makes the exponent positive. The distance goes to zero, so the three signs give **one common field** \(\varepsilon\) of dimension \(1/2\).

This also lets us compare their stress tensors. Rotate a pair of \(\varepsilon\)'s and keep the second angular harmonic. With the pair normalizations in the paper, the resulting state is four times the corresponding angular state of a spin pair. Since the scalar pair is common to all three signs, their stress states agree as well. The [angular calculation](/files/pei-2026-potts-four-state-cft.pdf#page=11) gives squared length \(1/128\) for that spin-pair state. The stress tensor is eight times this state, so \(c/2=8^2/128=1/2\). This fixes \(c=1\).

## Two ways to bring four points together

Use conformal symmetry to place the four spins at \(0,t,1,\infty\). The insertion at infinity means taking a distant spin and removing its known decay. With that convention the same constant from our unit triangle is \(K=\langle X(0)Y(1)Z(\infty)\rangle\), by conformal covariance. Consider

\[
 S(t)=\langle X(0)X(t)Y(1)Y(\infty)\rangle.
\]

Let \(t\) move along the interval from 0 to 1. The two ends give different information.

- **Near 0**, two copies of \(X\) meet. The leading term simply deletes the pair after normalization, so \(t^{1/4}S(t)\to1\).
- **Near 1**, an \(X\) meets a \(Y\). Their product carries the sign \(Z\). The [cluster comparison](/files/pei-2026-potts-four-state-cft.pdf#page=16) shows that the leading \(Z\) term has coefficient \(K\). The remaining three-point function of \(X,Z,Y\) contributes another \(K\).

Writing \(\rho=1-t\), the second statement says

\[
 \lim_{\rho\downarrow0}\rho^{1/8}S(1-\rho)=K^2.
\]

We know the normalization at one end and want a coefficient at the other. What ties the two ends together?

## A heat equation on a torus

Insert the common scalar at a fifth point \(z\). It satisfies a [second-order differential equation](/files/pei-2026-potts-four-state-cft.pdf#page=14) that relates motion of \(z\) to motion of the four spins. We can recover \(S(t)\) by moving the scalar up to a spin and reading off the leading term.

There is a useful change of coordinates. Take two copies of the sphere, slit each along two arcs pairing the four spin positions, and glue the opposite banks across the copies. The result is a torus. Near each of the four branch points the new coordinate is a square root of the old displacement. That is exactly the kind of variable we needed for the pair expansion.

On this cover, after removing known factors, the equation becomes

\[
 \partial_u^2\Psi=4\pi i\,\partial_\tau\Psi,
\]

together with its complex conjugate. Here \(u\) locates the scalar on the torus and \(\tau\) describes its shape. Moving \(t\) changes that shape. As for the usual heat equation, expanding in Fourier modes tells us how each mode evolves.

The calculation in [Sections 5.4–5.6](/files/pei-2026-potts-four-state-cft.pdf#page=20) uses the symmetries of the torus and the allowed half-integer powers at \(t=0\) to reduce the Fourier coefficients to even and odd rows, with a separate zero mode. The normalization at 0 fixes the even rows and the zero mode. At the other end, an uncancelled contribution would grow like \(\rho^{-1/4}\), faster than the cluster estimate allows. Cancellation forces the odd rows to have the opposite sign.

Here is where the number comes from. Write \(\tau=iy\) and let \(y\) decrease to zero. In the Gaussian sum, the alternating sign shifts an integer index by half a unit after Poisson summation. The two nearest values, \(-1/2\) and \(1/2\), contribute equally. This accounts for the factor of two below. The change of coordinates gives \(\rho\sim16e^{-\pi/y}\). Combining the two gives

\[
 K^2=2\cdot16^{-1/8}=\sqrt2.
\]

The cluster colouring rule makes the three-point function nonnegative. Taking the positive square root gives \(K=2^{1/4}\).

## From one constant to the full spin theory

The mixed constant starts a recursion for higher three-point coefficients. To see why this is useful, collect the \(X\)'s in one small disc, the \(Y\)'s in a second and the \(Z\)'s in a third. Within each disc we can use the one-sign formula. The recursion tells us how to pair the three resulting expansions. Each fixed order involves a finite calculation.

This works first for an odd number of each sign. For even counts, add a distant triple \(XYZ\), use the odd calculation and send the triple to infinity. Its own three-point function factors out. We can divide by it precisely because we have proved \(K\ne0\). Mixed moments with inconsistent parities vanish by colour symmetry.

The [reconstruction argument](/files/pei-2026-potts-four-state-cft.pdf#page=31) proves convergence for the grouped configurations. Real analyticity then determines the correlations at all distinct positions. A comparison with the inversion orbifold of the rank-one lattice \(\sqrt8\,\mathbb Z\) gives all eleven sectors of its extended symmetry algebra. The last step checks that spin products span each grade and that exterior spin measurements distinguish the states there. That is what lets us recover the products of the generated fields between finite-energy states on the sphere.

For a different use of the distinction between individual cluster partitions, see [quadratic logarithms in the four-state model](/post/potts-four-state-logarithms/).

---

*Yan Ru Pei · [Preprint](/files/pei-2026-potts-four-state-cft.pdf) · [Original edition on Zenodo](https://doi.org/10.5281/zenodo.25278029). This paper has not been peer reviewed.*
