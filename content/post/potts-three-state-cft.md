+++
title = "How two spins determine the three-state Potts conformal field theory"
date = "2026-12-16T09:00:08-08:00"
tags = ["statistical-mechanics","mathematics","potts-model","conformal-field-theory"]
description = "A proof walkthrough for the critical three-state Potts model. Two measurements of a spin pair force the central charge to be 4/5 and help determine the D₄ spectrum."
ShowToc = true
math = true
+++

Put two spins close together in the critical three-state Potts model. You can ask how quickly the rest of the system forgets about them as you shrink the pair. You can also ask how the answer changes as you rotate the pair. The first question gives a lower bound on the central charge. A measurement of the surrounding loops gives an upper bound. They meet at **4/5**.

[Read the paper (PDF, 59 pages)](/files/pei-2026-three-state-potts-cft.pdf)

<!--more-->

The central charge \(c\) measures the strength of fluctuations of the stress tensor, the field that records how correlations respond to a local change of coordinates. In my proof of the three-state Potts conformal field theory, the step that fixes \(c\) comes down to the squared length of a single vector. I want to explain where that vector comes from, and why knowing its length helps us count fields.

The proof rests on the convergence of the loops of the critical random-cluster model. I take it from an [OpenAI preprint](https://github.com/openai/math/blob/4eaee87548250b2682affda7d05d947c05554bae/preprints/Square-lattice-FK-interfaces-and-nested-loops-for-1-leq-q-lt-4-September-23-2026/paper.pdf) that is not refereed and whose proof a [public audit](https://doi.org/10.5281/zenodo.23748731) disputes. It also uses six other preprints, three of them mine, listed in Section 1.2 of the paper. An earlier version also assumed some analytic results on conformal blocks. The paper now proves what it needs in an appendix.

## What can a distant observer see?

Give the three colours the values \(1,\omega,\omega^2\), where \(\omega\) is a cube root of unity different from 1. Write \(\sigma\) for this spin. Changing all the colours cyclically multiplies \(\sigma\) by \(\omega\) and its conjugate \(\bar\sigma\) by \(\omega^{-1}\). The product of the two is neutral. It can therefore have a nonzero average even when each spin averages to zero.

I take the square-lattice scaling limit with all points distinct. Only then do I bring points together. In the continuum normalization, the average of a conjugate pair a distance \(\ell\) apart is \(\ell^{-4/15}\). Subtract this average from the pair. Call the resulting centred pair \(W\).

Here is a useful way to measure the size of \(W\). Put it inside a circle, reflect it across the circle, conjugate the spins, and correlate the two copies. Reflection positivity says that the resulting number, with the usual scale factors, is nonnegative. We can treat it as a squared length. This gives us a space of states in which to compare different pairs.

<figure class="math-figure">
  <a href="/img/post/potts/radial-pair.svg" target="_blank" rel="noopener">
    <img src="/img/post/potts/radial-pair.svg" width="720" height="356" loading="lazy" decoding="async" alt="Two spins at distances one half from the centre reflect to distance two. The second diagram shrinks only the inner pair by a factor of three.">
  </a>
  <figcaption>Reflect once, then leave the outer marks alone. The correlation on the left gives the squared length of the pair state. On the right it measures how much of that state survives a change of scale.</figcaption>
</figure>

Write \(D_r\) for shrinking the inside by a factor \(r\), including the scaling factors of its spins. The [lattice estimates](/files/pei-2026-three-state-potts-cft.pdf#page=5) give, for a fixed starting pair and small \(r\),

\[
  a\,r^{4/5}\leq \langle W,D_r W\rangle
  \leq b\,r^{4/5}
\]

with \(a,b>0\). **Both inequalities matter.** A component of dimension \(\Delta\) contributes a factor \(r^\Delta\), weighted by a squared length. These contributions cannot cancel. The upper bound rules out dimensions below \(4/5\). Divide by \(r^{4/5}\) and let \(r\) go to zero. Every contribution from above \(4/5\) fades away. The lower bound says something survives exactly at \(4/5\).

This argument works even before we know that the dimensions form a discrete list. The surviving rotation-invariant field, normalized to length one, is the thermal field \(\varepsilon\).

## What the loops tell us about stress

Average over the two ways of assigning the conjugate spins to the sites. Now rotate the pair by an angle \(\theta\). Multiply its response by \(e^{-2i\theta}\) and average over a full turn. The constant part disappears. This picks out the part that goes through two cycles per turn, the angular behaviour of the holomorphic stress tensor.

An angular frequency alone cannot tell us how strongly that field acts on a distant spin. To fix the scale, I use the random-cluster description of the model. I keep the cluster boundaries and the spin field together in the limit, so I can measure how the spins respond to the shape of a loop.

The [loop calculation](/files/pei-2026-three-state-potts-cft.pdf#page=18) weights small surrounding loops by their shape and selects the same second angular harmonic. Conditioning on a loop lets us map the region containing the observed spins to a standard domain. Part of the coordinate change is a global conformal symmetry and drops out. The first remaining term measures the response to the infinitesimal change \(z\mapsto z+\delta z^3\). This is the stress response, also called a Ward identity.

The same loop measurement paired with its reflection has limiting squared length \(2/5\). Keeping only the part detectable by spin observations is an orthogonal projection, so its length can only decrease. For the stress state \(T\) in the spin space this gives

\[
  \frac c2=\lVert T\rVert^2\leq \frac25.
\]

## A squared length gives the reverse inequality

This is where the thermal field comes back. The operators \(L_n\) are the modes of the stress tensor, obtained by integrating it around a circle. There are two ways to raise the scaling dimension of \(\varepsilon\) by two units on the holomorphic side. Apply \(L_{-2}\) once, or apply \(L_{-1}\) twice.

How close are the two resulting vectors? The thermal field has left and right weights \(2/5\) each. Substituting the left weight into the stress commutation relations gives the following [three inner products](/files/pei-2026-three-state-potts-cft.pdf#page=34). Write \(u=L_{-2}\varepsilon\) and \(v=L_{-1}^2\varepsilon\).

\[
 \begin{aligned}
 \lVert u\rVert^2&=\frac85+\frac c2,\\
 \langle u,v\rangle&=\frac{12}5,\\
 \lVert v\rVert^2&=\frac{72}{25}.
 \end{aligned}
\]

The best multiple of \(v\) to subtract from \(u\) is the projection coefficient \((12/5)/(72/25)=5/6\). The squared length left over is

\[
 \left\lVert u-\frac56v\right\rVert^2
 =\frac12\left(c-\frac45\right).
\]

A squared length cannot be negative. Hence \(c\geq4/5\). The loop estimate forces equality, so **the two ways of raising the dimension give exactly the same state up to the factor \(5/6\)**. This is a null relation. Inside any correlation we can replace one operation by the other.

We can now check what our rotating spin pair measured. Normalize the pair by its two-point function and take the coefficient of \(r^2 e^{2i\theta}\) at separation \(r\). Call that state \(U\). The Ward identity gives \(\langle T,U\rangle=1/15\). Dividing by \(\lVert T\rVert^2=2/5\) gives the projection \(T/6\). A second positivity test rules out any component perpendicular to \(T\). So the angular measurement on the spins alone recovers the very stress tensor we calibrated with loops.

## Why two spins suffice to find every primary

Knowing \(c\) still leaves a counting problem. A primary is a starting state for a family of fields obtained by acting with stress modes. Could some family first appear when we multiply, say, seven spins?

Suppose a new family first appears at length \(n\). Test an \(n\)-spin product against that primary. When two spins approach each other, every term that would reduce the test to a shorter spin product must vanish. This restriction applies to **every pair**, so there are \(n(n-1)/2\) restrictions on the same function.

The [growth argument](/files/pei-2026-three-state-potts-cft.pdf#page=41) moves the points along a complex line. Each pair now collides at a different value of one variable. Divide out the powers forced at those collisions. The functions that encode the possible intermediate fields are called conformal blocks. After the division, the norm of the vector of blocks stays bounded at every collision. If too many powers were required, this norm would also decay at infinity. The maximum principle would force it to vanish everywhere. Combining this bound with the allowed weights, and checking the few remaining cases, rules out a first appearance beyond two spins.

Finally, exchanging points in four-spin correlations tells us which pair projections are independent. This gives the [twelve primary lines of the D₄ spectrum](/files/pei-2026-three-state-potts-cft.pdf#page=44), grouped into six sectors of the extended symmetry algebra. Matching the normalizations then determines all separated spin correlations and the products of the generated fields between finite-energy states on the sphere.

In the [four-state model](/post/potts-four-state-cft/), the difficulty is already visible with three different ways of assigning signs to the colours. How do we tell whether the three measurements see the same field?

---

*Yan Ru Pei · [Preprint](/files/pei-2026-three-state-potts-cft.pdf) · [Zenodo](https://doi.org/10.5281/zenodo.25577577). This paper has not been peer reviewed.*
