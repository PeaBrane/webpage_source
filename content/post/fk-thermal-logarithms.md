+++
title = "Thermal degeneracy and logarithmic correlations in the critical random-cluster model"
date = "2026-12-16T09:00:05-08:00"
tags = ["statistical-mechanics","mathematics","percolation","conformal-field-theory"]
description = "Given assumed transfer and Ward properties, a thermal coefficient for two pair connections and a family of exact cluster partitions that detect a logarithm for 1 < q < 4."
ShowToc = true
+++

Take two pairs of marked points. Require each pair to be connected, allowing all four points to belong to a single cluster. Divide the joint probability by the product of the two pair probabilities and subtract one. What is the first term as one pair comes together?

[Read the paper (PDF, version 3, 10 pages)](/files/pei-2026-fk-thermal-logarithms.pdf)

<!--more-->

*Preprint by Yan Ru Pei. This manuscript has not been peer reviewed.*

## The thermal coefficient

Under the assumptions described below, I compute the coefficient in terms of gamma functions. At the Ising point, *q* = 2, it is exactly **1/4**. The same level-two equation that determines this number also forces a logarithmic term when we keep track of which clusters are distinct.

For each *r* ≥ 2, take *r* clusters joining two discs. Add a pair of marks in each disc that belong to a separate cluster on that side. A suitable test on these 2*r* + 4 marks detects a term linear in the logarithm of the radius.

## Scope

The theorem is conditional. It assumes the annular transfer estimates and separated Ward identities listed in Section 2 for 1 < *q* < 4, and the paper does not prove them. At *q* = 3 it also assumes continuity and uniform bounds, to isolate the scalar coefficient.

The scaling limits of the connection probabilities are taken from an earlier paper of mine. They rest on an OpenAI preprint that is not yet refereed; a public audit disputes a step that its proof shares with an earlier OpenAI preprint. The value of the point dimension also uses a preprint by Miller and Yuan. Version 1 of the paper, and of this post, did not say clearly that the properties are assumed, and did not mention these preprints.
