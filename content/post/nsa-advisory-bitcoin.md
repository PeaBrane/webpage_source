+++
title = "The NSA's post-quantum advisory, and what it might mean for Bitcoin"
date = "2026-12-03"
tags = ["cryptography", "elliptic-curves", "bitcoin", "quantum-computing"]
description = "On December 2 the NSA told national security systems to move to post-quantum cryptography immediately, citing discoveries disclosed by AI companies, and Bitcoin fell as much as 14% the next day. What the public documents say, which parts of Bitcoin they could touch, and which classical results would fit the clues."
ShowToc = true
+++

On December 2 the NSA told owners and operators of national security systems to accelerate their move to post-quantum cryptography immediately, citing recent discoveries that frontier AI companies had disclosed to the government. It did not say what the discoveries were. The next day Bitcoin fell as much as 14% intraday, to about $51,000, its largest one-day drop since the collapse of FTX. This post sorts out what the public documents say, which parts of Bitcoin they could touch, and which classical results would fit the clues.

<!--more-->

**Status.** Speculation from public documents as of December 3, 2026. I have no inside information, and the weights below are my own.

## What happened

- **November 30: Anthropic's lattice papers.** Anthropic released [four papers on lattices](https://github.com/anthropics/formal-math/tree/main/lattices), with a Lean formalization of their main theorems. The headline result is a quasi-polynomial *quantum* algorithm for search Module-LWE: for every fixed rank and all large power-of-two degrees n, it solves almost all instances in time 2<sup>O(log<sup>2</sup> n)</sup>, with a constant that grows like the eighth power of the rank. The release says the algorithms are not practical for the parameter sets of ML-KEM and ML-DSA, and the paper's own title calls them galactic. [Trail of Bits](https://blog.trailofbits.com/2026/12/01/answering-your-questions-about-anthropics-lattice-cryptography-results/) adds that the result does not touch RSA, elliptic curves, hashing or Bitcoin. (Paper 2 of the same release is the starting point of my [note on module lattices](/post/erh-free-module-lattices/).)
- **December 2: the NSA advisory.** The Cybersecurity Advisory *Immediate Actions to Push Toward Post-Quantum*:
  - **Inventory:** it asks systems to find "elliptic curves other than P-384 or P-521 for ECDH or ECDSA", and also EdDSA, deprecated Diffie-Hellman groups and pairing-based cryptography.
  - **Interim:** RSA-3072 or P-384 as the base for roots of trust, with 2048-bit RSA allowed for legacy support.
  - **Target:** CNSA 2.0, meaning ML-KEM-1024 and ML-DSA-87.
- **December 2: the government's framing.** A joint statement from ONCD, NSA and CISA said the recent advances "do not present an immediate and widespread threat to that cryptography." Eight companies (Amazon, Anthropic, Apple, Cloudflare, Google, Microsoft, OpenAI and Oracle) issued a [joint statement](https://www.securityweek.com/governments-tech-giants-urge-faster-transition-to-post-quantum-cryptography/) backing the migration.
- **December 2, evening: Valsorda's reading.** Filippo Valsorda, who maintains Go's cryptography libraries, [read the advisory](https://words.filippo.io/nsa-advisory/) as pointing to a classical attack. In his view, 256-bit curves (P-256 and Curve25519) "are likely broken or significantly weaker than we thought." He considers RSA and P-384 a possible stopgap and ML-KEM and ML-DSA sound. He does not mention secp256k1.
- **December 3: Cloudflare and the market.**
  - Cloudflare [moved its fully post-quantum target](https://blog.cloudflare.com/project-quantum-leap/) from 2029 to 2027, and its CEO [said publicly](https://gizmodo.com/cloudflare-ceo-sparks-massive-crypto-sell-off-with-encryption-warning-2000848670) that the company had been briefed.
  - Bitcoin fell, with more than $2 billion of leveraged positions liquidated.
  - The drop extended a slide already under way: Bitcoin lost [23% in November](https://www.ig.com/uk/news-and-trade-ideas/bitcoin-price-crashes-10-as-quantum-computing-fears-and-etf-outflows-hit-crypto-261203), while US spot Bitcoin ETFs saw record outflows.

## What Bitcoin's security rests on

- **Ownership: signatures on secp256k1.** These are ECDSA, plus Schnorr signatures since Taproot.
  - **The curve:** y<sup>2</sup> = x<sup>3</sup> + 7 over F<sub>p</sub> with p = 2<sup>256</sup> − 2<sup>32</sup> − 977. It has prime order and j-invariant 0.
  - **Security:** forging a signature means solving the elliptic-curve discrete logarithm problem (ECDLP). The curve's order-six automorphism group gives Pollard rho a √3 speedup on top of the usual √2 from negation, which leaves about 127 bits of classical security.
  - **Exposure:** this is the part any new ECDLP attack, classical or quantum, would hit.
- **Mining and addresses: SHA-256** (and RIPEMD-160 inside HASH160). Grover's algorithm gives at most a square-root speedup, which error-correction overhead and its serial depth largely cancel for mining. Nothing in this week's news concerns hash functions.
- **RSA: not used anywhere in Bitcoin.**

On the quantum side, Google [estimated in March](https://postquantum.com/security-pqc/google-quantum-bitcoin-ecdlp/) that Shor's algorithm breaks secp256k1 with fewer than 500,000 superconducting physical qubits. A September paper ([arXiv:2609.05625](https://arxiv.org/abs/2609.05625)) estimates about 19,400 trapped-ion qubits running for about 26 days. For comparison, [Gidney's 2025 estimate](https://arxiv.org/abs/2505.15917) for RSA-2048 is under a million noisy qubits running for under a week. Nothing close to either exists. The largest error-corrected demonstrations so far are dozens of logical qubits. This week's worry is a classical result, not a machine.

## What the wording constrains

1. **The cutoff sits between 256-bit and 384-bit curves.** Generic attacks on an n-bit curve cost about 2<sup>n/2</sup>. Consider an attack that cut the exponent to about n/3. It would put 256-bit curves at about 2<sup>85</sup>, within reach of a state, and leave P-384 at about 2<sup>128</sup>. That fits the advisory.
2. **But the list is not new.** P-384 and P-521 as the only elliptic curves, with no EdDSA, no small Diffie-Hellman groups and no pairings, is already CNSA 2.0 policy. On its own, the list is weak evidence.
3. **RSA is kept as the interim choice.** A factoring advance is unlikely to be the news.
4. **The remedies include applying vendor updates and reissuing certificates.** These fit implementation problems as well as new mathematics.
5. **"No immediate and widespread threat."** Either the costs are still high, or the affected deployments are narrow.
6. **Something real was disclosed.** The companies said they were briefed, and Cloudflare moved its deadline two years earlier.

## Candidate results, ranked

The weights are rough, and more than one could be true: the advisory speaks of discoveries, plural.

1. **A classical ECDLP improvement for prime-field curves, about 28%.** For example, summation polynomials or index calculus finally giving 2<sup>cn</sup> with c < 1/2.
   - *Fits:* the 256/384 cutoff and Valsorda's reading.
   - *Against:* it would be the biggest result in the area in decades, and the cutoff predates it.
   - *secp256k1:* very likely affected.
2. **AI-scaled implementation or protocol attacks, about 23%.** Nonce bias, side channels, weak key generation of the ROCA kind, invalid-curve attacks.
   - *Fits:* "systems currently in use", vendor updates, certificate reissue, "not widespread".
   - *Against:* it does not explain a list of algorithms to leave.
   - *secp256k1:* depends on the wallet. The core library, libsecp256k1, is heavily audited, and most wallets derive nonces deterministically (RFC 6979).
3. **A number-field-sieve improvement for discrete logarithms in finite fields, about 20%.**
   - *Fits:* the explicit mention of deprecated Diffie-Hellman groups and pairing-based cryptography. Pairing curves have already lost security this way: BN254 went from 128 bits to about 100.
   - *Against:* it does not explain the elliptic-curve list, unless that line is CNSA boilerplate.
   - *secp256k1:* not affected, because its embedding degree is enormous. Pairing curves such as BN254 and BLS12-381, and the systems built on them, would take the hit.
4. **A weakness tied to curve structure, about 12%.** For example, small CM discriminant, efficient endomorphisms, or one particular curve model.
   - *Fits:* EdDSA is named separately.
   - *Against:* P-256 and Curve25519 share little structure.
   - *secp256k1:* either way. With j = 0 and discriminant −3, it is the most structured of the three.
5. **A factoring advance, about 7%.** RSA being kept argues against it.
6. **A classical improvement against lattices, about 5%.** The advisory still prescribes ML-KEM-1024 and ML-DSA-87. For Bitcoin this matters only for the choice of what to migrate to.
7. **A policy push with nothing new behind it, about 3%.** The briefings argue against it.
8. **Hash functions or symmetric ciphers, about 2%.** There is no hint of this, and SHA-384 and AES-256 remain in CNSA 2.0. This is the only route to SHA-256.

**Net for Bitcoin:**
- About 30% that secp256k1 is materially weakened: mostly candidate 1, plus part of candidate 4.
- About 45% that the disclosed results do not reach Bitcoin's mathematics at all.
- The rest is unclear.

## Why Bitcoin is exposed anyway

- **Migration is slow.** A website rotates certificates in months. Bitcoin needs a soft fork and then action from every owner of every coin.
  - [BIP-360](https://github.com/bitcoin/bips/blob/master/bip-0360.mediawiki) (Pay-to-Merkle-Root, a Taproot-like output without the key-path spend) is a draft.
  - [BIP-361](https://github.com/bitcoin/bips/blob/master/bip-0361.mediawiki), a pre-announced sunset of ECDSA and Schnorr signatures, is a draft and contested.
- **Many public keys are already on chain.** This includes pay-to-public-key outputs (most early mined coins among them), reused addresses, and Taproot key-path outputs. Public estimates range from about 6 to 7 million BTC, roughly a third of supply. A coin behind a hashed address is exposed only between broadcast and confirmation.
- **The replacements have tradeoffs.**
  - Lattice signatures (ML-DSA, FN-DSA) are compact.
  - Hash-based SLH-DSA reduces to the security of the hash, at about 8 to 50 KB per signature.
  - This week's lattice result is a small argument for the hash-based option.

## Was the sell-off overdone?

Three things moved together: a downtrend already two months old, a flush of leveraged positions, and a repricing of tail risk.

- **What the drop implies.** Suppose the whole 14% were news. Then a risk-neutral market would be adding about 14 points of probability to near-total loss. Net out the forced selling and the trend, and it is more like high single digits.
- **Overdone.** That is a lot for a hint that no one has confirmed, and whose most-cited reading does not name Bitcoin's curve.
- **Not irrational.** The one credible hint points at the kind of mathematics Bitcoin's ownership rests on, and Bitcoin is the slowest system there is to migrate.

## What would settle it

- **A disclosure** from the NSA or the companies.
- **A public discrete logarithm on a 160- to 200-bit prime-field curve.** That would separate candidates 1 and 3 at once.
- **Any statement on secp256k1 specifically.**
- **On chain: whether long-dormant coins keep moving** to hash-protected addresses. Four wallets from 2010 moved 50 BTC each on December 3.

## References

- Anthropic, *Four papers on lattices: a Lean 4 formalization* (November 30, 2026), [GitHub](https://github.com/anthropics/formal-math/tree/main/lattices).
- Trail of Bits, *Answering your questions about Anthropic's lattice cryptography results* (December 1, 2026), [blog](https://blog.trailofbits.com/2026/12/01/answering-your-questions-about-anthropics-lattice-cryptography-results/).
- NSA, *Immediate Actions to Push Toward Post-Quantum*, Cybersecurity Advisory (December 2, 2026), [PDF](https://media.defense.gov/2026/Dec/01/2004039413/-1/-1/0/CSA_Immediate_Actions_Push_Toward_PQC.PDF).
- ONCD, NSA and CISA, *Joint statement on recent advances in cryptographic and AI capabilities* (December 2, 2026), [nsa.gov](https://www.nsa.gov/Press-Room/Press-Releases-Statements/Press-Release-View/Article/4662453/joint-statement-from-oncd-nsa-and-cisa-on-recent-advances-in-cryptographic-and/).
- F. Valsorda, *What to make of the NSA advisory* (December 2, 2026), [blog](https://words.filippo.io/nsa-advisory/).
- Cloudflare, *Cloudflare will be fully post-quantum in 2027* (December 3, 2026), [blog](https://blog.cloudflare.com/project-quantum-leap/).
- C. Gidney, *How to factor 2048 bit RSA integers with less than a million noisy qubits* (2025), [arXiv:2505.15917](https://arxiv.org/abs/2505.15917).
- *Computing 256-bit elliptic curve discrete logarithms in 26 days on a fault-tolerant trapped-ion quantum computer with 20,000 qubits* (2026), [arXiv:2609.05625](https://arxiv.org/abs/2609.05625).
- BIP-360, *Pay-to-Merkle-Root*, and BIP-361, *Post Quantum Migration and Legacy Signature Sunset*, [bitcoin/bips](https://github.com/bitcoin/bips).
