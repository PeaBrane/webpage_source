+++
title = "Three counterexamples in a paper on quantum speed limits"
description = "A claim-by-claim check of three bounds in Epstein and Whaley (2017), with small quantum circuits, corrected statements and exact arithmetic."
date = "2026-12-16T19:05:00-08:00"
tags = ["mathematical-physics", "quantum-computing"]
math = true
+++

Two spins exchange states. The excitation arrives at the other end with probability one. A formula in the paper gives an upper bound of zero. The trouble starts when a negative lower bound is squared.

<!--more-->

This ledger covers three statements in Jeffrey M. Epstein and K. Birgitta Whaley, [*Quantum speed limits for quantum-information-processing tasks*](https://doi.org/10.1103/PhysRevA.95.042314), *Physical Review A* **95**, 042314 (2017). All numbers below refer to the [published PDF](https://journals.aps.org/pra/pdf/10.1103/PhysRevA.95.042314). The swap example uses a unitary preparation, so it still applies after the correction to Theorem 1.

| Journal location | What fails | Correction |
| --- | --- | --- |
| [Eqs. (13)–(14)](#swap) | Perfect transfer violates the probability bound. | Take the positive part before squaring. |
| [Theorem 1, Eq. (5)](#filter) | A local filter changes the remote state even at zero coupling. | Require a unitary preparation. |
| [Theorem 3, Eq. (21)](#direction) | Both commutator bounds vanish while the final correlation is one. | Reverse the first commutator’s arguments. |

These are checks of the stated inequalities. None of the examples demonstrates a violation of the paper’s proposed spin-chain speed limit. The calculations and suggested corrections below have not been peer reviewed.

## A perfect swap gives an upper bound of zero {#swap}

[Page 042314-3, Eqs. (12)–(14)](https://journals.aps.org/pra/pdf/10.1103/PhysRevA.95.042314#page=3). Start with one excitation on the first spin. Write \(p\) for the probability of finding it on the last spin at time \(t\).

The paper measures how much an operator on one region can influence another. For a unitary \(T\), let \(c_T(U,V)\) be the smallest coefficient allowed in Eq. (4). In operator norm this means

\[
 c_T(U,V)=\sup_{\|A_U\|,\|B_V\|\le 1}
 \|[T A_U T^\dagger,B_V]\|.
\]

The order matters. The first argument is where the operator starts. The second is where we test it. Write \(c\) for the coefficient from the first spin to the last. Equation (14) gives \(p\le c(2-c)\).

Take two spins and let the Hamiltonian be the swap operator \(S\), in units with \(\hbar=1\). It preserves excitation number. Since \(S^2=I\),

\[
 e^{-i(\pi/2)S}=-iS.
\]

Thus \(|10\rangle\) goes to \(-i|01\rangle\) and \(p=1\). The first spin’s Pauli \(X\) moves to the second spin, where its commutator with Pauli \(Z\) has norm two. The triangle inequality gives the matching upper bound, so \(c=2\). Equation (14) now reads \(1\le 0\).

**Correction.** Equation (12) gives \(F=\sqrt{1-p}\), and the fidelity estimate gives \(F\ge 1-c\). When \(c>1\), squaring this last inequality is invalid. Using \(F\ge 0\) first gives

\[
 p \le 1-\max\{0,1-c\}^2 .
\]

This agrees with Eq. (14) throughout \(0\le c\le 1\), precisely the range where the estimate is useful. For larger \(c\) it gives \(p\le 1\).

## A local filter changes a conditional state {#filter}

[Page 042314-2, Theorem 1 and Eq. (5)](https://journals.aps.org/pra/pdf/10.1103/PhysRevA.95.042314#page=2). The theorem compares the reduced states on \(Y\) obtained by evolving \(\rho\) and \(A\rho A^\dagger\). It requires \(T\) to be unitary and describes \(A\) as an operator on \(X\). Its bound on the root fidelity is

\[
 F\ge 1-c_T(X,Y)\|A\|.
\]

Take one qubit on each side, \(T=I\), and the Bell state

\[
 |\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt 2 .
\]

Set \(A=\sqrt 2\,|0\rangle\langle 0|\) on \(X\). Both inputs to the theorem have trace one. In fact \(A|\Phi^+\rangle=|00\rangle\). The two states on \(Y\) are \(I/2\) and \(|0\rangle\langle0|\), with fidelity \(1/\sqrt 2\). Operators on separate qubits commute, so \(c_T(X,Y)=0\) and the theorem requires \(F\ge 1\).

The factor \(\sqrt 2\) incorporates normalization after selecting outcome zero on \(X\). This is a conditional preparation. The remote observer who does not learn the outcome still sees \(I/2\). There is no signaling paradox.

**Correction.** Require \(A\) to be unitary, as the spin-flip example in the paper already is. To see why this suffices, set \(A_T=TAT^\dagger\). For any observable \(B\) on \(Y\) of norm at most one,

\[
 \|A_T^\dagger B A_T-B\|
 =\|A_T^\dagger[B,A_T]\|\le c_T(X,Y).
\]

Taking expectations and then the supremum bounds the trace norm of the difference of the reduced states by \(c_T(X,Y)\). The fidelity inequality used on page 042314-2 gives the stronger \(F\ge 1-c_T(X,Y)/2\).

## A correlation travels in the missing direction {#direction}

[Page 042314-3, Theorem 3 and Eqs. (21)–(22)](https://journals.aps.org/pra/pdf/10.1103/PhysRevA.95.042314#page=3). This is Theorem 4 in the [open manuscript](https://arxiv.org/pdf/1612.04767v2#page=4). Start four qubits in \(|0000\rangle\). Split them into \(Z=\{1,2\}\) and \(\bar Z=\{3,4\}\). The two observed regions are \(X=\{1\}\) and \(Y=\{4\}\).

Write \(C(A,B)=\langle AB\rangle-\langle A\rangle\langle B\rangle\) for the connected correlation. For observables of norm at most one on \(X,Y\), Eq. (21) bounds its final magnitude by

\[
 f_0(Z,\bar Z)+2(a+b+ab),
 \qquad a=c_T(X,\bar Z),\quad b=c_T(Z,Y).
\]

The initial state is a product, so the initial correlation bound \(f_0\) can be zero for every disjoint pair. If \(a=b=0\), the formula predicts zero final correlation.

The unitary \(T\) acts in two steps.

1. Apply a Hadamard to qubit 3 and a controlled-NOT from 3 to 4. This makes a Bell pair on 3 and 4.
2. Move the contents of sites \(1,2,3\) to \(2,3,1\), respectively. Leave site 4 in place.

An operator initially on 1 ends up on 2. It commutes with every operator on 3 and 4. An operator initially on the pair 1 and 2 ends up on the pair 2 and 3. It commutes with every operator on 4. **Both coefficients in Eq. (21) vanish.**

The Bell pair now occupies sites 1 and 4. Measuring Pauli \(Z\) on those sites gives identical random signs. Both individual means vanish, so

\[
 \langle Z_1 Z_4\rangle-\langle Z_1\rangle\langle Z_4\rangle
 =1.
\]

**Correction.** To evaluate an output observable \(A\) in the input state we need \(T^\dagger A T\). Equation (22) instead uses \(TAT^\dagger\). Unitary invariance of the commutator norm gives \(c_{T^\dagger}(U,V)=c_T(V,U)\). Thus the two coefficients needed for the output correlation are

\[
 c_T(\bar Z,X)\quad\text{and}\quad c_T(Z,Y).
\]

The first detects exactly what happened here. Information entered site 1 from the far side of the cut.

To check the repair, average each pulled-back observable over unitary conjugations on the opposite side of the cut, as in Eq. (1). The averages have norm at most one and live on opposite sides. The two changes in operator norm are bounded by the respective coefficients above, since each change averages differences of the form \(D-UDU^\dagger=[D,U]U^\dagger\).

Replace the observables one at a time. A change of size \(\epsilon\) changes each term in the definition of \(C\) by at most \(\epsilon\). This gives the bound

\[
 |C_{\rm out}(A,B)|\le f_0(Z,\bar Z)
 +2\big[c_T(\bar Z,X)+c_T(Z,Y)\big].
\]

Any common bound valid in both directions also works.

## Reproduce the three checks

[Download the Python script](/files/quantum_checks.py) and run `python3 quantum_checks.py` with assertions enabled. It uses only the standard library. It computes the reduced states, checks the swap commutator and tests the four-qubit circuit on generators of the local operator algebras. All calculations use integers or exact fractions.
