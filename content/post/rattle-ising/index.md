+++
title = "Every spin is right and the energy is wrong"
description = "How a missing factor of two survives a Monte Carlo trace, and what Rattle can prove from a seed to the final energy of an Ising lattice."
date = "2026-12-22"
draft = false
tags = ["monte-carlo", "spin-glass", "formal-verification", "rust"]
math = true
+++

Suppose I give you two runs of an Ising simulation. Same initial condition, same temperature, same random numbers. You can inspect every single spin after every attempted flip, and they all agree. Yet when I estimate the specific heat from the fluctuations in energy along each run, one answer is **a quarter** of the other.

I had my fair share of trouble debugging Monte Carlo code back in grad school. This particular bug I put in on purpose. I wanted to see if I could get the compiler to catch it.

The difficulty with tracing is knowing where to look. A single sweep of a \(128 \times 128\) lattice gives me 16,384 decisions to inspect. In this example I could check all of them against a reference and still miss the error.

<!--more-->

[Read the 14-page preprint](/files/rattle-ising.html) · [PDF](/files/pei-2026-rattle-ising.pdf) · [Source and data on Zenodo](https://doi.org/10.5281/zenodo.25581885)

## Where the factor of two comes from

In [Peapods](/post/peapods/), a spin \(s_i\) is either \(+1\) or \(-1\). Put one at each site of a square lattice. A bond \(J_{ij}=+1\) favors agreement between neighbors, \(-1\) favors disagreement, and zero removes the interaction. Counting each bond once gives the energy

\[
H = -\sum_{\langle i,j\rangle} J_{ij}s_i s_j.
\]

A sweep visits each site and gives the spin a chance to flip. In the ideal Metropolis rule we accept whenever \(\Delta H\le 0\). An uphill move still has a chance \(e^{-\Delta H/T}\) of going through at temperature \(T\), in units where \(k_B=1\). We use the new spin immediately, so it matters what the next site sees.

Luckily we can skip summing over the entire lattice each time. Only the bonds touching the spin can change.

![At x = 0 the left neighbor wraps to x = 3. Four positive neighbors with unit bonds give field = 4. Flipping spin from −1 to +1 gives gain = 4, interaction = 8 and magnetization = 2.](lattice.svg)

Take the marked spin. Its left neighbor is in column 3 because the lattice wraps around. The sum of its neighbors weighted by their bonds is the local field \(h_i=\sum_j J_{ij}s_j\), called `field` in the code. Here it's 4. The four bonds contribute \(s_i h_i=-4\) to the quantity I keep track of, **minus** the energy. After the flip they contribute \(+4\). That's a change of 8.

Here's the arithmetic in pseudocode. The result gives the new spin, the proposed `gain` (half the drop in energy), the change in \(-H\) and the change in magnetization \(M=\sum_i s_i\).

```text
gain = -spin * field
if accepted:
    return (-spin, gain, interaction = 2 * gain, magnetization = -2 * spin)
else:
    return ( spin, gain, interaction = 0,        magnetization = 0)
```

Imagine I compute the initial energy exactly, then keep a running total using only these increments. Drop the 2 in `2 * gain` and every energy increment is halved. The acceptance decision has already been made using `gain`, so the spins carry on as before. Along a single run the recorded energy is now halfway between the initial and the true energy. Halving the fluctuations divides their variance by four. And the specific heat per spin is precisely \(\mathrm{Var}(H)/(N T^2)\) for \(N\) spins.

## Can I make that a compiler error?

[Rattle](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56) is a Rust-like research language with formal verification built into the compiler. You write down [what a function assumes and what it promises](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/GUIDE.md#contracts) using `requires` and `ensures`. In a checked build the compiler turns these into statements about its intermediate representation and has the AnTT proof assistant check the proofs. The translation into that representation is [one of the things we still trust](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/docs/THREAT_MODEL.md#what-is-trusted).

An assertion inside a test checks the inputs I remembered to give it. An `ensures` clause asks for a proof for every input allowed by `requires`. If the prover can't establish the claim, I can help it with a proof or look for a mistake. Failure to find a proof by itself doesn't tell me which to do.

Here are three actual clauses from my `flip` function.

```text
ensures gained { accepted ≡ true → result.interaction ≡ pos 2 *ℤ result.gain }
ensures no_gain { accepted ≡ false → result.interaction ≡ pos 0 }
ensures magnetization_delta { result.magnetization ≡ result.spin -ℤ spin }
```

Read `pos 2` as the integer 2 and `*ℤ` as ordinary integer multiplication. I changed the multiplier in the implementation to 1 and left the contract alone. The build failed at `gained`. The checker even supplied a counterexample.

```text
spin = +1     field = +1     accepted = true
gain = −1     reported change in −H = −1     required = −2
```

You might wonder how four neighbors give an odd field. One of the bonds can be zero. More to the point, the proof for the original function covers both spins, every 32-bit signed field we can safely negate, and both decisions. The caller supplies `accepted`. A typo like `draw <= threshold` in place of `draw < threshold` would slip right past this proof.

I can make the same mistake twice, of course. So can a coding agent writing the implementation and its contract together. My favorite check here is a second function, `check_step`, that never mentions the factor of two. Here's the first part in pseudocode.

```text
result = flip(spin, field, accepted)
before = spin * field
after  = result.spin * field
assert result.interaction == after - before
```

I wrote `check_step` to return an error code on disagreement, then required `ensures consistent { result ≡ 0 }`. The interesting part is that the two sides of the comparison have different origins. One comes from the incremental update. The other comes straight from the definition of the energy.

## Whose bond is it?

The snag is that `check_step` takes `field` on faith. Go back to the picture and change just the bond across the seam to \(-1\). The field drops from 4 to 2. Where does the code read that minus sign?

Each site stores the bond to its right. The left bond of column 0 lives at column 3. Here are the two horizontal terms in the original square lattice loop, with `row = y * width` and `i = row + x`.

```rust
+ term(s[row + right], bonds[2 * i + 1])
+ term(s[row + left], bonds[2 * (row + left) + 1])
```

![At site 4, the negative left bond comes from slot 15 at site 7. The positive right bond comes from slot 9 at site 4.](bond-index.svg)

Here `row` is the starting index of the second row. Each site has two slots, down and right, so the horizontal bond at site 7 lives at `2 * 7 + 1 = 15`.

Use `i` twice and every array access is still in bounds. In the original picture you even get the right answer. With the negative bond, try flipping the marked spin **back** from \(+1\) to \(-1\). The move costs 4 units of energy. The buggy version charges 8. At \(T=2\) the acceptance probability drops from about 14% to 2%. Either run will give you a perfectly plausible trace of accepted and rejected moves.

I checked the coordinate arithmetic in Rattle. `adjacent(0, 4)` returns `(1, 3)`. For every allowed position, `check_axis` proves that stepping right then left gets you home, likewise left then right, and that the site and its two neighbors are distinct. Try that last condition on a row of length two and you'll see why I require at least three.

In pseudocode those two round trips are just

```text
next, prev = adjacent(pos, len)
assert adjacent(next, len).prev == pos
assert adjacent(prev, len).next == pos
```

Both round trips still work if I use `i` twice. So I tried asking for the whole sweep.

## What should be true halfway through?

I gave the compiler a rectangle whose width and height are known only at runtime, a spin at every site, two bonds per site, a list of random draws and a table of acceptance thresholds. I wanted to visit the sites in order and compare the result with a slower implementation that reads every neighbor directly.

The first build printed 113 proof goals. This included things as mundane as whether adding one to the loop index could overflow. With two loop invariants and a measure of how much work remained in each loop, the list shrank to eight. Those eight took most of the work.

Imagine stopping just before site 4 in the picture. Sites 0 through 3 have had a chance to flip. Everyone else is still waiting. Call this mixed state `s` and the original state `start`. Here's the invariant in pseudocode.

```text
s == reference_after(start, draws, thresholds, i)
de == H(s) - H(start)
dm == M(s) - M(start)
```

At `i = 0` both differences are zero. At `i = width * height` the three lines give me exactly what I wanted. The interesting question is why they survive *one more step*.

Go back to the horizontal bond in slot 15. When I flip site 4, the two horizontal bonds that can change are the one **starting** at 4 and the one **ending** at 4. That second bond starts at 7. In a sum over bonds stored by source, I have to wait until I reach 7 to count it, even though the spin I changed was 4.

I wrote the missing argument in AnTT, Rattle's proof language. For each direction, I proved that every other term in the sum stays put. Then I added the two directions. If the old spin is \(s_i\) and the new one is \(s'_i\), the full sum changes by

\[
H(s') - H(s) = -(s'_i - s_i)\,\texttt{field}.
\]

This handles a rejection, too. It gives zero because the two spins are equal. The compiler can now connect the running total to the sum over the entire lattice **after every visit**. It also checked that a separate recount at the end agrees with both totals.

That proof covers one system, both sides at least three and at most \(2^{24}\) sites. I supplied the draws and thresholds so I could ask what happens for *any* choices of those integers. A perfectly proved implementation will still sample the wrong physics if I give it the wrong thresholds.

## Why draw a number for a move you'll accept anyway?

Suppose the Metropolis rule says a flip is certain. I can save a little work by skipping the call to the random number generator. The spin at this site comes out exactly the same. What happens at the next site?

```text
                             site 0      site 1      site 2
acceptance threshold          100%         50%         ...
one draw per site             0.8          0.2         0.7
skip the first draw            —           0.8         0.2
```

Site 1 accepts in the first run and rejects in the second. Both programs could be perfectly good Monte Carlo samplers. They disagree about what the seed means. If I want to reproduce a run from grad school, that distinction matters.

So I tried a second version. I gave it a seed, a system index and a sweep count. It builds its own neighbor and acceptance tables and advances a four-word generator. Here’s one of the promises I asked the compiler to check, in pseudocode.

```text
n = width * height
words = n * sweeps + (n if random_initial_spins else 0)
ensures final_rng == advance_by(stream(seed, system), words)
```

Look at what drops out of the right-hand side. I don't have to know which flips succeeded, or even what the bonds were. On a 4 by 3 lattice, five sweeps and a random start leave me exactly 72 words into the stream. The proof works for any 32-bit unsigned sweep count, including zero. It also checks the spins against a reference at every step and the final energy and magnetization against their global sums.

I did make one choice about temperature. I supply the weight \(e^{-2/T}\) as an integer divided by 65,536. Rattle checks how the program turns that fraction into nine integer thresholds for Metropolis or Gibbs. Converting a floating-point temperature to the right weight is still outside the proof. So is the question of how long I should run before I trust a measurement.

Does that rounding matter? Take the smallest positive weight, \(1/65536\). Suppose a spin agrees with all four neighbors and each bond is +1. Flipping it costs 8 units of energy, so its Metropolis probability is \((1/65536)^4 = 2^{-64}\). With a 62-bit draw, rounding the threshold down makes the move impossible.

I tested every representable weight and every pair of opposite nonzero gains for both rules. In all 524,296 cases, the uphill probability and the appropriately weighted reverse probability differed by less than \(2^{-62}\), assuming uniform draws. That sounds tiny. For the move I just described, the relative error is **100%**.

## Predict the next run

Here's a trick from spin glasses. Pick a sign \(\eta_i\) independently at each site and change the inputs by

\[
s_i \mapsto \eta_i s_i,\qquad
J_{ij} \mapsto \eta_i\eta_j J_{ij}.
\]

Each sign occurs twice in \(J_{ij}s_i s_j\), so every bond contribution stays put. This is a *gauge transformation*. At a site with \(\eta_i=-1\), both `spin` and `field` reverse. Their product stays the same. With the same random draws I can predict the entire second trajectory just by changing the signs on the first one.

Locally, `check_step` proves that reversing both inputs leaves `gain` and `interaction` unchanged and reverses the output spin and the magnetization increment for the same decision.

For the full sweep I tested that prediction. The loop I timed is a separate program written in the Rust dialect that both Rattle and `rustc` can compile. It generates its own random numbers and can interleave several systems. The proof above covers the single-system Rattle program.

I replayed small lattices against the Peapods sweep and a slow reference that sums all the bonds from scratch. All 576 sweep prefixes and 72 sign transformations agreed. I also fed two systems the same first draw, 2880, with thresholds of 2880 and 2881. Only the second one accepted, as it should.

## What happens when I optimize it?

In the faster version I precompute a neighbor table and carry the spin I just updated into the next iteration. That saves me a load. Now I need one more invariant.

```text
j = index of the left neighbor
left = s[j] if j > i else prev[k]
# ... compute the field and attempt a flip ...
prev[k] = new_spin
```

Here `k` labels an independent system. Everywhere inside a row, `prev[k]` has to equal the **updated** spin at the previous site. At the start of a row it's the wrong spin entirely. Look at the second figure again. I just finished site 3 and I'm at site 4. I need site 7, which I haven't visited yet in this sweep.

I tried breaking the two verified loops one line at a time.

| Change | Where the proof failed |
|---|---|
| Always use the cached spin | The left neighbor at a row boundary |
| Drop the 2 in `de -= 2 * gain` | The difference between the two global energy sums |
| Accept ties with `<=` | The proposal in the mathematical reference |
| Rotate by 44 bits instead of 45 | The next state of the generator |
| Forget to divide by 1 + weight for Gibbs | The exact threshold |

I like the tie example because the energy and magnetization could still be exactly right for every configuration I visited. I'd simply be visiting the wrong configurations.

## What did it cost?

I found a speedup in Peapods itself along the way. The spins and bonds fit into single bytes. Does it matter if I widen them to 32 bits before multiplying them or widen the product afterwards?

```rust
i32::from(spin * coupling)
i32::from(spin) * i32::from(coupling)
```

The answers agree for every allowed spin and bond. The timings differed. Multiplying in 32 bits helped on the square lattice and hurt on the cubic one. I kept the change for the square loop that interleaves four independent systems. In 24 paired runs per case, the three 2D simulations took about 14% less time with identical state checksums.

So would I switch the simulator to Rattle? I wanted a smaller binary and at most a 3% slowdown. Here are a few measurements from one x86-64 Linux worker on Modal. Each entry is the median number of nanoseconds per attempted flip after subtracting setup time.

| Lattice and rule | Systems | Original Rattle | Tuned Rattle | Peapods (Rust) |
|---|---:|---:|---:|---:|
| 64² Metropolis | 1 | 13.81 | 9.76 | 8.05 |
| 64² Gibbs | 4 | 8.74 | 7.10 | 6.20 |
| 16³ Metropolis | 4 | 10.35 | 8.20 | 8.20 |

The tuned Rattle program took 12–30% less time than my first version across all eight cases. The table of neighbors costs extra memory. Only the last case shown here cleared my speed cutoff against Peapods. Against `rustc` compiling the exact same tuned source, all eight missed. I'd keep the simulator in Rust.

The part that surprised me was the size. With both programs statically linked and stripped, Rattle came in at 203,576 bytes to Rust's 434,776. That's for a standalone program that runs the sweep. I haven't measured a Python wheel.

<details>
<summary>Which build am I timing?</summary>

I used Rattle `3237c1496` and Rust 1.90.0. The sweep timings above are for checked Rattle builds. For compile time I wanted to see the cost of building from scratch with [proofs disabled](https://github.com/anthropics/rattle/blob/3237c1496bb7566637d2bacf51c67d8c984d4e56/rattle/README.md#building-without-proofs). Across three fresh containers, with compilers and standard libraries available, the median application build took 0.39 seconds for Rattle and 1.34 seconds for optimized Rust. Enabling the full link-time optimization I used in the Rust benchmark brought that to 3.68 seconds. Starting with empty Bazel caches and building the Rattle library inputs too took 31 seconds. I only compiled the unproved binaries.

</details>

The [public pilot and benchmark tables](https://github.com/PeaBrane/peapods/tree/main/experiments/rattle) include the [first sweep proof](https://github.com/PeaBrane/peapods/tree/main/experiments/rattle/sweep) with supplied draws.

## Coming back to the missing two

If all I checked was the symmetry between two runs, the version with the missing factor of two would pass too. **Half the right answer is just as symmetric as the right answer.** That's why I still want the check that counts the bonds.

## What if both implementations agree?

I tried this with a cluster move on a square of four spins. Three bonds favor agreement. The fourth favors disagreement. Try drawing the four spins on a napkin and satisfying all four bonds. Whichever way you start, you come back to a contradiction.

Now put **two copies** of the spins on that square. A bond that both copies satisfy can turn blue. A bond that just one copy satisfies can turn red. Starting from one site, I need to know how far I can get following only blue bonds, and how far I can get following either color. Those two sets tell me which spins to flip.

One implementation colors the whole square first. The other makes decisions only as it reaches each bond. I gave each bond a four-sided die, numbered 0 through 3. A blue opportunity succeeds on 0, 1 or 2. A red one succeeds on 0 or 1.

There are only 256 ways to set the eight spins and 256 ways to roll the four dice. I can check every one. For each starting configuration and seed site, both searches gave exactly the same distribution of the two sets.

Then I changed the red rule in both programs. **Only a roll of 0 would now succeed.** The comparison still passed.

| Red succeeds on | Searches agree | Stationary energy per copy |
| --- | --- | ---: |
| 0 or 1 | Yes | −1.2000 |
| 0 only | Yes | −1.3484 |

The temperature I wanted was the same in both cases. I could calculate its target energy, −1.2, directly from the spin configurations. To see where each program actually settled, I counted the transitions and solved for the probabilities that stay unchanged after one move.

The change was deliberate. It made a condition in the proof visible. The red and blue probabilities have to fit together for the balance argument to work. Rattle checked that argument for a fixed compatible coloring. The [four-site calculation](https://github.com/PeaBrane/peapods/tree/a2d846ab266f3bdb8ed3fd0130047cad348b35ce/experiments/rattle/results) let me ask a separate question about what happens when I break the condition. Section 7 of the [paper](/files/rattle-ising.html) also tries a much smaller perturbation, rounding the probabilities at six different precisions.
