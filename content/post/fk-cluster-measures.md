+++
title = "From point connectivities to cluster measures in the planar random-cluster model"
date = "2026-12-16T09:00:04-08:00"
tags = ["statistical-mechanics","mathematics","percolation","probability"]
description = "Point data determine the law of cluster masses across windows. Given two theorems from unrefereed preprints, the limit is the same on the square lattice and on fixed bi-periodic isoradial graphs."
ShowToc = true
+++

A cluster can pass through two observation windows. If we record its mass in each window separately, we can lose the information that both pieces belonged to the same cluster. Can connection probabilities at finitely many points recover that correspondence?

[Read the paper (PDF, version 3, 12 pages)](/files/pei-2026-fk-cluster-measures.pdf)

<!--more-->

*Preprint by Yan Ru Pei. This manuscript has not been peer reviewed.*

## Recovering a collection of measures

The input consists of probabilities that specified groups of marks lie in common clusters. Each group has at least two marks, and different groups may share a cluster. Integrating these probabilities gives moments of the collection weighted by squared mass.

Under a factorial moment bound, the data at all finite orders determine the law of the collection, including multiplicities. The reconstruction can even detect quadratic mass lost into clusters whose individual masses vanish.

## Comparing lattices

For 1 ≤ *q* < 4, I obtain the same limiting collection on the square lattice and on each fixed bi-periodic isoradial graph. This result rests on two theorems from preprints that are not yet refereed. Hansen and Manolescu compare the loops on the two graphs. I use their proof together with additional arguments from a [separate note](/files/papers/fixed-angle-estimates-for-rotational-invariance-of-critical-random-cluster-models-complete-proofs.html). OpenAI proves convergence of the loops on the square lattice, which I take as given; a public audit disputes a step that this proof shares with an earlier OpenAI preprint. The reconstruction theorem above needs neither. Version 1 of the paper, and of this post, did not state these conditions.

The normalization accounts for the area represented by a vertex and its probability of reaching a fixed Euclidean distance. In this application no quadratic mass disappears at zero. The limit keeps the restrictions of each positive cluster to all of the chosen windows together.
