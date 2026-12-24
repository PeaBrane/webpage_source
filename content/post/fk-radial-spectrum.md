+++
title = "A discrete radial spectrum for planar random-cluster connectivities"
date = "2026-12-16T09:00:06-08:00"
tags = ["statistical-mechanics","mathematics","percolation","conformal-field-theory"]
description = "Given the scaling limits of the point probabilities, a common set of radial exponents governs the probabilities of prescribed cluster partitions for 1 ≤ q < 4."
ShowToc = true
+++

Mark a few points in a small disc and a few more outside it. Specify exactly which marks belong to the same cluster. As the disc shrinks, do we need a new list of scaling exponents every time we add another mark?

[Read the paper (PDF, version 2, 17 pages)](/files/pei-2026-fk-radial-spectrum.pdf)

<!--more-->

*Preprint by Yan Ru Pei. This manuscript has not been peer reviewed.*

## One spectrum for all finite configurations

For critical square-lattice random-cluster models at each fixed 1 ≤ q < 4, one locally discrete set of exponents works for every finite number of marks. After the point normalization, each connectivity has an expansion to any prescribed finite order. The terms can carry powers of the logarithm of the radius and integer angular frequencies.

Below each fixed order, only finitely many independent coefficients are needed to couple the inner and outer configurations.

The result takes the scaling limits of the point probabilities as given, from an earlier paper of mine. They rest on an OpenAI preprint that is not yet refereed; a public audit disputes a step that its proof shares with an earlier OpenAI preprint. The value of the point dimension also uses a preprint by Miller and Yuan. Version 1 of the paper did not state this status, and an earlier version of this post did not mention the condition.

## The cost of keeping clusters distinct

Require exactly *r* distinct clusters to reach from the inner marks to the outer ones, with *r* ≥ 2. The lowest order attainable over these tests grows between positive multiples of *r*². A rotationally invariant term attains it.

The question of [summing radial expansions at fixed separation](/post/fk-operator-products/) requires a further estimate.
