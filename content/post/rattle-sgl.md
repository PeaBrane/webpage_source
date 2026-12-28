+++
title = "Who owns the KV cache after you press Stop?"
description = "How I use Rattle and AnTT to check scheduling decisions in rattle-sgl, and why a page of keys and values sometimes travels backwards between two GPUs."
date = "2026-12-27"
draft = false
tags = ["llm-inference", "distributed-systems", "formal-verification", "rust"]
+++

In [one of my tests](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/tests/split_peer.py#L132-L151) for [rattle-sgl](https://github.com/PeaBrane/rattle-sgl), I cancel a request, read the end of its response stream, and check how many pages of GPU memory it still has pinned. **The test fails if the answer is zero.**

Then I let one message through and check again. This time the answer had better be zero.

<!--more-->

When I worked on the [KV-aware router in Dynamo](/post/dynamo/#kv-aware-router), I spent a lot of time figuring out how much of a prompt each worker already had cached. In rattle-sgl I get to follow the request all the way to the worker. By the time it gets there, is that cache entry still safe to use?

I'm building rattle-sgl, an inference engine along the lines of [SGLang](https://github.com/sgl-project/sglang). I want to formally verify the decisions that let one request affect another. The Stop button is a good place to start.

## One pin and ten pages

As a transformer reads a prompt, it saves keys and values for attention so it can look back at earlier tokens without computing them all over again. I store this **KV cache** in pages of 16 tokens. Pinning a page keeps the allocator from giving its storage to somebody else.

Suppose a copy into page 7 is still in flight when I cancel request A. I give page 7 to B, which writes its own keys and values. Then A's copy finishes on top of B's data. I can throw away every token A generated and still get the wrong answer **on B**.

The test runs Qwen3-0.6B on two NVIDIA L4s. One GPU processes the prompt (*prefill*, P) and sends KV to the other GPU, which generates the continuation (*decode*, D). I hold back the acknowledgment of a P → D copy. In this test the copy has already finished. From the scheduler's point of view, it's indistinguishable from one that's still writing.

The prompt is 152 tokens of a pencil inventory. I ask for eight more. Generating the eighth token only requires feeding back the first seven, so the [scheduler reserves](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/src/admit.rt) room for 159 positions, or ten pages. At the instant I cancel, it's pinned one page and promised space for nine more.

Stop closes the stream to new output. Bytes already queued can still arrive. The scheduler keeps the pin, the reservation and a **ticket**, a unique number it assigned to this copy. When I let the acknowledgment with that ticket through, the scheduler drops the pin and refunds the unused capacity. The client gets no second end-of-stream message.

## What can I get the compiler to check?

A few days ago I wrote about [using Rattle for an Ising simulation](/post/rattle-ising/). [Rattle](https://github.com/anthropics/rattle) is a Rust-like language where I can specify what a function assumes on entry and what it promises on return. The compiler generates proof obligations for its intermediate representation, and AnTT checks the proofs.

I use Rattle where a mistake in one request can corrupt another. A Rattle process admits requests, batches prompt chunks and decode steps, assigns pages and decides which predictions may enter the stream. A [Rust frontend](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/docs/native.md) uses Dynamo's libraries for chat templates and tokenization and handles streaming. A [Rust worker](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/docs/device.md) packs the batch and waits on GPU events. I can still write the model in Python and PyTorch.

There's a bit of arithmetic I like in [`stream_step`](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/src/stream_gate.rt), the function the server calls for Stop and ordinary completions. Writing true as 1 and false as 0, I can paraphrase one of its contracts as

```text
closed_before + decided_to_close = closed_after
```

Add that up over any number of steps. All the intermediate values of `closed` cancel. If I started open and ended closed, I must have decided to end the stream exactly once. A second equation tracks retirement. A request counts as retired once it's closed and has no outstanding ticket.

The [AnTT proof](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/proofs/History.antt) connects dispatch, Stop and completion for one ordinary request. It also rules out new output commits once the request is closed. I wanted to know what happens if another request comes in between those two changes, so there's a [second proof](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/src/peer_trace.rt) for one particular interleaving. Here are the page reference counts in that example.

| Event | Shared prefix | A's page | B's page |
| --- | ---: | ---: | ---: |
| Stop A in flight | 1 | 1 | 0 |
| B shares the prefix and starts writing | 2 | 1 | 1 |
| A's late reply arrives | 1 | 0 | 1 |
| Replay A's reply against B | 1 | 0 | 1 |

That proof uses one token per page. Replaying the reply leaves B's ticket intact. The [split handoff](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/src/handoff.rt) has its own checks. In both cases I still rely on the event loop to select the right request, preserve its page table and apply each decision once.

I also trust the worker to report completion only after every kernel and transfer using the granted memory has finished. A timeout can't tell me that. Progress depends on fair scheduling and workers eventually finishing and getting their replies through.

## Sometimes the KV goes backwards

In my [mini-Dynamo](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/docs/local-index.md), each frontend keeps its own index of the prefixes workers have cached. It weighs GPU hits, copies in CPU memory and queue length. The index can be stale. The frontend sends the full prompt anyway, and the worker checks what it can actually reuse.

Here's a 65-token prompt from the [two-GPU run](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/notes/protocols.md#independent-prefill-and-decode-cpu-tiers).

| Prompt positions | Where the KV came from |
| --- | --- |
| 1–16 | Both GPUs already had it. |
| 17–32 | D restored a page from its CPU cache and sent it back to P. |
| 33–65 | P computed the remaining 33 positions and sent the new KV to D. |

Why send anything backwards? On an earlier turn, D handled a short append locally. Only D kept the complete second page. Now P needs to attend to that page to process the longer suffix. Sending those 16 positions back saves P from recomputing them. Whether that saves *time* depends on the cost of the copy.

In another case I started with a 13-token prompt. Three generated tokens finished the page on D. I evicted the GPU copies and had a fresh worker fetch that page from D's CPU cache. Its eight output tokens matched a cold run exactly.

All ten comparisons matched token for token. Seven compared split execution with an ordinary worker and one repeated a request after GPU eviction. Those eight covered 68 output token IDs. The other two checked a CPU restore and the fresh worker's reply against their respective cold runs. I supplied the peer hints directly, so this test tells me about reuse once a worker is chosen. It says little about how well the router chooses.

## How fast is it?

In an [earlier Qwen3-0.6B comparison](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/notes/measurements.md#eight-token-support-ticket-extraction) on one L4, rattle-sgl still used a Python device worker. Both engines extracted the right eight-digit order number from all 768 synthetic support messages. A single client sent token IDs, reused 384 cached prompt tokens and waited for each complete eight-token reply with streaming off. The median request rates were **16.25 per second for rattle-sgl and 12.58 for SGLang 0.5.6.post2**.

I wouldn't extrapolate that to chat or the two-GPU setup. On a [different eight-token task](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/notes/measurements.md#eight-token-inventory-continuation), rattle-sgl said “other” where SGLang said “empty.” I stopped the comparison. Replaying the prompt in chunks on my worker gave those two words exactly the same score in BF16. Processing the entire prompt at once favored “empty.”

The [proof I'd like next](https://github.com/PeaBrane/rattle-sgl/blob/142861c89b7c0f463412f7d579d6ff27d5594dc3/notes/scheduler.md#from-admission-to-the-last-pin) goes back to the counter in the first test. Zero was right at the end only because A was alone. In the two-request example, I want to see two pages still pinned, and I care **which two**. Keeping A's private page and freeing B's would give me exactly the same count. I'd like to prove that the running server keeps the right pages for every ordering of requests it allows.

[Source and build instructions](https://github.com/PeaBrane/rattle-sgl) · [Try Qwen3-0.6B](https://huggingface.co/spaces/PeaBrane/rattle-sgl-lite) · [Try Nemotron 3 Nano](https://huggingface.co/spaces/PeaBrane/rattle-sgl)

The chat demos use a separate adapter with the checked scheduler and Transformers on shared ZeroGPU. Availability depends on quota.
