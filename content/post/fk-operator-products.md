+++
title = "Convergent operator products for planar random-cluster connectivities"
date = "2026-12-16T09:00:01-08:00"
tags = ["statistical-mechanics","mathematics","percolation","conformal-field-theory"]
description = "A conditional summation theorem with exponentially small error when several groups of marked points approach one another at different speeds."
ShowToc = true
+++

Two functions can agree to every order near a collision and still differ at every positive separation. For example, adding exp(−1/ρ) changes none of the power-series coefficients at ρ = 0. What extra control lets us recover a connectivity from its expansion?

[Read the paper (PDF, version 3, 10 pages)](/files/pei-2026-fk-operator-products.pdf)

<!--more-->

*Preprint by Yan Ru Pei. This manuscript has not been peer reviewed.*

## Summing the expansion

The paper gives a conditional summation theorem for ordinary random-cluster connectivities on a fixed tree of separated discs. It assumes [radial expansions](/post/fk-radial-spectrum/) that are uniform in the other variables, together with a simultaneous bound in complex logarithmic coordinates. Section 2 derives this bound from local estimates, which the paper also assumes and does not verify.

Each approximation keeps the low exponents exactly and combines finitely many higher ones in overlapping bands. The error falls exponentially in the cutoff once the discs are sufficiently separated. One group can shrink much faster than another.

The summation argument works for any function with these properties. That the connection probabilities have scaling limits at all is taken from an earlier paper of mine. It rests on an OpenAI preprint that is not yet refereed; a public audit disputes a step that its proof shares with an earlier OpenAI preprint. Version 1 of the paper did not say this, and it stated the assumptions in the theorem but not in the abstract. An earlier version of this post did not call the result conditional.

## What the coefficients determine

Within the assumed analytic class, agreement of all the tested coefficients, including the logarithmic ones, gives agreement on the connected space of distinct plane configurations. Convergence applies to the completed bands. Individual terms inside a band can be large and cancel.
