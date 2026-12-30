+++
title = "Which answer to Two Sum should the compiler reject?"
description = "What I learned proving 86 LeetCode solutions in Rattle and AnTT. Step through Two Sum, then try the same question on an Ising spin and a KV cache."
date = "2026-12-29"
draft = false
tags = ["formal-verification", "algorithms", "monte-carlo", "llm-inference"]
+++

Find two numbers in `[3, 1, 3, 2, 5, 3]` that add up to eight. Give me their indices, starting at zero.

My program returns `(2, 4)`. I'd be happy if it returned `(0, 4)`. If it returned `(4, 5)`, I'd want the compiler to reject it.

All three pairs add up to eight. What did I leave out of the question?

<!--more-->

**Tell me as soon as you know.** Imagine I'm feeding you the numbers one at a time. When I give you the 5, you've already seen two 3s. You can point to either of them. You have no business asking me for another number.

[LeetCode's Two Sum](https://leetcode.com/problems/two-sum/) promises a unique solution. I dropped that promise so I could ask what happens when there are several answers, or none at all. It was the first problem I wanted to try in [Rattle](https://github.com/anthropics/rattle), a Rust-like language that lets me put a mathematical claim on a function and have the compiler check a proof of it.

I ended up doing [the whole LeetCode 75](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/STUDY.md), plus Two Sum and [ten more problems](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/TRANSFER.md) I picked with Monte Carlo and LLM inference in mind. I wanted a collection of small programs where I could work out exactly what information an optimization lets me throw away.

## What did the hash table forget?

At position `j`, I look up `8 - xs[j]` in a hash table of values I've seen. On a hit I'm done. On a miss I put `xs[j]` in the table with index `j`. The order matters. If I put a 4 in before looking up its partner, I can pair it with itself.

I can keep the first index for each value or overwrite it every time I see the value again. My code does the latter. For comparison, give the whole table just one slot, so it can only remember the last number I read.

Select index 4, then 5 in this little JavaScript simulation. Each row stops when it finds a pair.

{{< two-sum-trace >}}

At index 4 the first two tables disagree about **where** they saw a 3. The third has forgotten **whether** it saw one.

In fact, the one-slot table was in trouble well before the 5 arrived. After reading `[3, 1]` it has exactly the same contents as after reading `[2, 1]`. Neither prefix contains a solution. Now append a 5 to both. If all I can consult is that one entry, how am I going to give different answers?

Here's the part of [my Rattle contract](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/src/main.rt#L167-L188) that rules out `(4, 5)`.

```text
ensures first { (i j : ℕ) → result ≡ Some (i, j) → specs.NoPair xs.now target j }
```

[`NoPair`](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/specs/Lib.antt#L104-L117) says there's no solution strictly before `j`. So if I return a pair ending at index 5, I owe you a proof that the first five numbers contain no pair. You can refute that with `(0, 4)`. The other two clauses say that the indices I return really do form a pair, and that if I return `None` there is no pair anywhere.

The nice part is that the same argument proves both kinds of negative answer. Suppose I've ruled out all pairs in the prefix. Every new pair has to end at the number I just read. A failed lookup rules those out too, **provided a missing key really is absent from the prefix**. That's the second half of [`Seen`](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/specs/Lib.antt#L113-L117). The first half says that every successful lookup points to a real earlier occurrence.

I put `Seen` and `NoPair` together in the [loop invariant](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/proofs/Invariants.antt#L112-L117). Rattle asks me to prove that it's true before the loop and that one more iteration preserves it. I write those proofs in [AnTT](https://github.com/anthropics/rattle/tree/3237c1496bb7566637d2bacf51c67d8c984d4e56/antt).

There's a small loophole in my request to tell me as soon as you know. What I actually specified was the earliest possible **second index**. A program could read the entire array and still satisfy that contract. If I care when a streaming implementation stops reading, I need to specify that separately.

## Can I throw away the answer?

In [House Robber](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/src/rob.rt) I can take money from any set of houses as long as no two are adjacent. For `[2, 7, 9, 3, 1]`, the answer is 12. The program keeps two running scores. By the time it returns, it has no list of houses to show me.

The proof does. Here's the definition I put in [antt-algorithms](https://github.com/PeaBrane/antt-algorithms/blob/ff40853ebd02b951b1617f019ae90acf2bb0b366/src/Common.antt#L6-L7).

```text
IsMaximum feasible best = feasible best × ((s : ℕ) → feasible s → s ≤ best)
```

The left side of the product gives me a way to make 12. Take the houses worth 2, 9 and 1. The right side rules out every larger score. If I'd only asked for the right side, the sum of **all** the houses would have passed.

That little definition is where I draw the line between the exercise and the library. The library knows what it means to maximize a score. Only [the House Robber proof](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/specs/Rob.antt#L40-L47) knows that taking the last house means skipping its neighbor. It builds a legal selection for the winning score without allocating a list in the running program.

For [Maximum Average Subarray](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/src/average.rt), I can even throw away the division. Every candidate has the same positive denominator. I return the winning sum and the window length. [antt-numerics](https://github.com/PeaBrane/antt-numerics/blob/839d94f8278a719d8530728d326f4c45b42e13bd/src/Signed.antt) lets me [prove separately](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/specs/Average.antt) that this ratio beats or ties every competitor and that truncating it at a chosen scale costs less than one unit at that scale.

## Two ways to get the same spin

I ran into a more interesting version of this question in [my Ising simulation](/post/rattle-ising/). If I save just the last spin, how much can I tell about the decisions that got me there?

Here's a [one-spin experiment in antt-probability](https://github.com/PeaBrane/antt-probability/blob/88b202573ac1165be0f84107c5c69de422e650f0/examples/src/Coupling.antt). Start down. Draw two independent uniform integers from 0 through 7. Feed the same two draws to both tables, flipping the spin each time the draw falls strictly below its current cutoff.

| Current spin | Table A | Table B |
| --- | ---: | ---: |
| Down | 5 | 6 |
| Up | 3 | 2 |

Try the draws **5, then 3**. On the first draw A stays down and B flips up. On the second, A flips up and B stays up. If you only inspect the final spin, the runs agree.

Of the 64 equally likely pairs of draws, **49** give the same history. As long as the spins agree, seven of the eight possible draws keep them together. Another **three** histories split and rejoin. They start with 5 and end with 2, 3 or 4. So the final spins agree **52** times. And if all I measure is the frequency of up spins, I see 40 in A and 48 in B.

In [Peapods](https://github.com/PeaBrane/peapods/blob/c6f5fcc7e8912cff507ee4173bc932a25669f8bc/experiments/rattle/sweep/specs/Lib.antt#L141-L167) the corresponding draw has 2⁶² possibilities. For two cutoffs in range, the number of words on which the decisions disagree is exactly the distance between the cutoffs. I can prove that by counting the integers between them. I don't have to run 2⁶² trials. Turning the count into a probability assumes a uniform draw.

## Which two pages?

In [Number of Islands](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/src/islands.rt#L70-L84), I gave myself a follow-up question. After labeling the islands, can I tell whether you can walk from one cell to another if somebody adds a bridge?

Knowing the number of islands won't help much. Knowing **which cells belong together** suffices. I only have to read four labels, one at each end of your walk and one at each end of the bridge. Either you could already walk there, or you can cross the bridge in one direction or the other. [antt-traversal](https://github.com/PeaBrane/antt-traversal/blob/e5db2961afc6a1015cfbce545ab0b5f71bc3ee71/src/Connectivity.antt#L88-L128) proves why the old labels and the new edges suffice even for a batch of bridges.

I ended [my last post](/post/rattle-sgl/) with a similar problem. Two requests share a page of the KV cache. A finishes. I expect two pages to stay pinned for B. **Which two?**

Say A owns pages 0 and 1, and B owns 0 and 2. Before the release the reference counts are `[2, 1, 1]`. Afterwards I want `[1, 0, 1]`. The counts `[1, 1, 0]` would give me the right number of pinned pages while freeing B's private page.

I can now [prove a piece of this in rattle-sgl](https://github.com/PeaBrane/rattle-sgl/blob/e4bcf18a3f1793242752ca545f6c11e19e476d93/docs/systems.md#closing-a-shared-row). Given an accurate inventory of owners, [antt-systems](https://github.com/PeaBrane/antt-systems/blob/cd021455d1b4eab5ae3d8c19a257976aef8fc905/src/Reclamation.antt) proves that a successful release leaves every remaining owner with its pages. I still need the host to identify the right request and tell me when the GPU has finished writing.

That takes me back to Two Sum. A table can tell the truth about every entry it contains and still give me the wrong answer. The question I now ask first is **what would a missing entry let me conclude?**

---

[Browse the 86 solutions](https://github.com/PeaBrane/rattle-leetcode) · [Read the proofs](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/PROOFS.md) · [Run the checks](https://github.com/PeaBrane/rattle-leetcode/tree/2ad85113590172c234797ac37344d49bef65e66d#reproduce)

Each exercise has an independent runtime check. I also keep [102 deliberate mistakes](https://github.com/PeaBrane/rattle-leetcode/blob/2ad85113590172c234797ac37344d49bef65e66d/verify.sh#L110-L117) that have to fail at specific proof goals. For Two Sum, try returning the same index twice. Then try returning `None` on a hit. They break different promises.
