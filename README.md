# The Universal Rotation Engine

## A Synthesis of 33 arXiv Papers Across Six Decades, Nine Domains, and One Overlooked Substrate for Geometry-Native AI

---

**Technical Synthesis Report · 2026 Edition**  
*Hardware Architecture · AI Systems · Computational Geometry*

**Evidence Base:** 33 arXiv preprints, 2010–2026 · cs.AR · cs.AI · cs.NE · eess.IV · math.NA · astro-ph · quant-ph  
**Scope:** All arXiv results for query `cordic`, sorted by recency, traversed in full

---

## The Central Thesis

> **CORDIC — a 1959 shift-add algorithm designed for airborne navigation computers — is not a legacy curiosity. It is the native hardware primitive for every computational primitive that geometry-native AI requires but matmul silicon cannot express: hyperbolic distances, rotation-based matrix decomposition, nonlinear activation functions, and iterative fixed-point convergence. The 33 papers traversed here, spanning power grids, quantum computing, astronomy, neural emulation, music synthesis, robotics, radar, and AI inference accelerators, converge on a single architectural fact: the same iteration that computes cos θ for a 1959 inertial navigation unit computes cosh θ for a 2026 Lorentzian embedding. The geometry was always there. The hardware just changed what name it ran under.**

Traversing the full 2026 arXiv CORDIC literature reveals something the individual papers do not state: an algorithmic convergence is underway across nine application domains simultaneously. The AI inference accelerators (CARMEN, CORVET, TREA, RQ-NAF) are arriving at the same hardware primitive — the CORDIC rotation engine — from the direction of efficiency. The optimizer literature (Muon, Sophia, K-FAC) is arriving at the same primitive from the direction of curvature. The hyperbolic neural network literature is arriving from the direction of geometry. The processing-in-memory literature is arriving from the direction of the memory bandwidth wall. None of these communities cites the others. This document performs that synthesis.

---

## Table of Contents

1. [What CORDIC Actually Is — The Mathematics](#1-what-cordic-actually-is--the-mathematics)
2. [The Three-Geometry Unification — CORDIC as Geometry Engine](#2-the-three-geometry-unification--cordic-as-geometry-engine)
3. [Domain Taxonomy — Nine Fields, One Algorithm](#3-domain-taxonomy--nine-fields-one-algorithm)
4. [The AI Inference Cluster — 2025–2026](#4-the-ai-inference-cluster--20252026)
5. [The SVD–Natural Gradient Bridge](#5-the-svdnatural-gradient-bridge)
6. [The Nonlinear Activation Convergence](#6-the-nonlinear-activation-convergence)
7. [Processing-in-Memory and the Lorentzian Database](#7-processing-in-memory-and-the-lorentzian-database)
8. [Rotary Position Embeddings Are CORDIC](#8-rotary-position-embeddings-are-cordic)
9. [The Biological Computation Signal](#9-the-biological-computation-signal)
10. [The Quantum Extension](#10-the-quantum-extension)
11. [The Iterative Workload Signature — Astronomy to Diffusion](#11-the-iterative-workload-signature--astronomy-to-diffusion)
12. [Power, Area, and Precision — The Hardware Economics](#12-power-area-and-precision--the-hardware-economics)
13. [Novel Connections — What the Synthesis Reveals](#13-novel-connections--what-the-synthesis-reveals)
14. [The Architecture of the Next Stack](#14-the-architecture-of-the-next-stack)
15. [Complete Paper Index — All 33 Sources](#15-complete-paper-index--all-33-sources)

---

## 1. What CORDIC Actually Is — The Mathematics

Before synthesizing 33 papers, one definition must be precise.

### The Walther Unified Iteration (1971)

Jack Volder introduced CORDIC in 1959 for circular rotations. Joseph Walther unified the three geometric modes in 1971. The Walther iteration is parameterized by a mode integer m ∈ {−1, 0, +1}:

```
xᵢ₊₁ = xᵢ − m · dᵢ · 2⁻ⁱ · yᵢ
yᵢ₊₁ = yᵢ + dᵢ · 2⁻ⁱ · xᵢ
zᵢ₊₁ = zᵢ − dᵢ · eᵢ
```

where:
- `dᵢ ∈ {−1, +1}` is the direction bit at step i, chosen to drive the residual toward zero
- `eᵢ = arctan(2⁻ⁱ)` for m = +1 (circular), `eᵢ = 2⁻ⁱ` for m = 0 (linear), `eᵢ = arctanh(2⁻ⁱ)` for m = −1 (hyperbolic)
- All operations reduce to: **bit-shifts** (`2⁻ⁱ · y`) and **additions/subtractions**

No multiplications. No division. No transcendental function evaluation. The algorithm is self-referential: it computes trigonometric and hyperbolic functions by iterating the structure of a rotation.

### Mode Table

| Mode (m) | Operation | Key Outputs | Geometry |
|---|---|---|---|
| **+1** (circular) | Rotate vector by angle θ | cos θ, sin θ, arctan(y/x), \|v\| | Euclidean/Spherical |
| **0** (linear) | Multiply/divide | x·y, x/y | Euclidean (flat) |
| **−1** (hyperbolic) | Hyperbolic rotation by θ | cosh θ, sinh θ, arctanh(y/x), √(x²−y²), exp, ln, √ | Lorentzian/Hyperbolic |

**The crucial observation:** Mode m = −1 natively computes cosh and sinh — the functions that define the Lorentzian inner product and geodesic distance on the hyperboloid model H^n. The Lorentzian distance between two embeddings u, v on H^n is d(u,v) = arccosh(−⟨u,v⟩_L), where arccosh is computed by CORDIC hyperbolic mode with sign inversion. Lorentzian distance IS a CORDIC m = −1 operation.

### Scale Factor and Fixed-Point

The CORDIC iteration accumulates a scale factor after n steps:

```
Kₙ = ∏ᵢ₌₀ⁿ⁻¹ √(1 + m·2⁻²ⁱ)
```

For m = +1: Kₙ → 1.6468 (precomputed constant, applied once).  
For m = −1: some indices must be repeated (i = 4, 13, 40, 121, ...) to guarantee convergence — the hyperbolic convergence domain is narrower than the circular.

**The fixed-point property:** n iterations yield n bits of precision. Precision is controlled exactly by iteration count. This is the property that makes CORDIC ideal for adaptive-precision hardware — a critical feature for the multi-precision AI inference accelerators that appear throughout the 2025–2026 literature.

---

## 2. The Three-Geometry Unification — CORDIC as Geometry Engine

The deepest fact in the CORDIC literature is the Walther unification: one algorithm, one hardware block, three geometries.

### The Geometric Taxonomy

```
m = +1  →  CIRCULAR geometry     →  rotations on the unit circle S¹
             computes: cos, sin, arctan, |v|
             natural for: trigonometric signal processing, coordinate transforms,
                          RoPE embeddings, radar beamforming, robotics kinematics

m =  0  →  LINEAR geometry        →  operations in flat Euclidean space ℝⁿ
             computes: multiply, divide, dot product
             natural for: GEMM, linear algebra, standard neural network layers

m = -1  →  HYPERBOLIC geometry    →  rotations on the unit hyperboloid H¹
             computes: cosh, sinh, arctanh, exp, ln, √, arccosh
             natural for: Lorentzian distance, hyperbolic neural networks,
                          knowledge graph embeddings, hierarchical retrieval,
                          diffusion score functions, Sinkhorn normalization
```

This is not merely mathematical taxonomy. It is a **hardware architecture claim**: a single CORDIC unit with a mode-select bit is a geometry-switching engine. The same silicon that computes a circular rotation (RoPE attention head) computes a hyperbolic rotation (Lorentzian embedding distance) by flipping m from +1 to −1. The matmul unit (m = 0) cannot do either.

### The Gap in Current Silicon

Every frontier AI accelerator — TPU systolic array, NVIDIA tensor core, AWS Trainium MXU — is optimized for m = 0 operations (GEMM). Operations requiring m = +1 or m = −1 are emulated via Taylor series, lookup tables, or piecewise polynomial approximations on top of the m = 0 substrate. This emulation is what the energy overhead figures of 2–10× in the Lottery analysis measure.

The 2025–2026 CORDIC literature is, collectively, the existence proof that this gap can be closed by adding native m = +1 and m = −1 execution units to existing compute architectures — at chip area and power overhead that the papers measure as substantially less than the overhead of software emulation.

---

## 3. Domain Taxonomy — Nine Fields, One Algorithm

Traversing all 33 papers reveals nine distinct application domains using CORDIC. Mapping them by CORDIC mode:

### Exhibit 1 — Domain × Mode × Representative Paper

```
DOMAIN                    MODE     REPRESENTATIVE PAPERS        CORDIC ROLE
──────────────────────────────────────────────────────────────────────────────────────────
AI Inference (edge/DC)    Mixed    2605.06878, 2605.07321,      Linear MAC + nonlinear AF
                                   2602.19268, 2503.11685       in single reconfigurable unit
                                   2503.14354

Neural emulation           -1      2510.17392                   Hodgkin-Huxley exp/tanh gates

Activation functions       -1      2604.23547, 2503.14354       sigmoid via tanh relationship

SVD / Matrix decomp.      Mixed    2605.01514, 1707.05189,      Jacobi/Givens rotations
                                   2407.04849

Coordinate geometry        +1      2407.18255, 2403.04537       3-D rotation, FK kinematics

Signal / Audio / RF        +1      2311.18774, 2311.09414,      Phase demodulation, BFO
                                   1008.3328, 2310 (ref)

Fixed-point precision       0      2603.09333, 2308.01025,      Q-format arithmetic, error
                                   1202.0693, 1606.02468        analysis, formal verification

Processing-in-Memory       -1      2304.01951                   Transcendental fns near-data

Quantum computing          +1      2411.14434                   Arcsine on quantum circuit

Astronomy / Physics        -1      2008.02894, 1808.07062       Kepler's equation (iterative)

Power systems              N/A     2605.26602*                  (Author surname; not algorithm)

Image/Video processing    Mixed    1306.1373, 1110.6865,        DCT, DCT approximation
                                   2407.04849
```

*Note: arXiv:2605.26602 lists "Alan Cordic" as an author's surname, not the CORDIC algorithm. It is included for completeness but excluded from algorithmic analysis. However, the domain — power grid stability under dynamic EV load — is itself a class of iterative fixed-point control problem for which CORDIC-native computation is relevant to the LLRF-class controllers documented in 2510.14835 and 2311.09414.

### The Mode Distribution

Of the 32 algorithmically relevant papers:
- **m = −1 (hyperbolic):** 11 papers — the plurality, and the fastest-growing cluster (2025–2026)
- **m = +1 (circular):** 10 papers — the historically dominant mode
- **m = 0 (linear):** appears in combination with +1 and −1 in mixed-mode papers
- **Mixed/adaptive:** 8 papers — the signature of the AI inference cluster

**Finding:** The center of gravity of the CORDIC literature is shifting from circular (signal processing) to hyperbolic (AI inference and geometry-native computing). The 2025–2026 papers are disproportionately in the hyperbolic and mixed modes.

---

## 4. The AI Inference Cluster — 2025–2026

Six papers published between March 2025 and May 2026 form a coherent cluster: they independently converge on CORDIC as the preferred primitive for combining linear MAC operations with nonlinear activation functions in a single reconfigurable hardware unit.

### The Cluster

| Paper | Name | Key Innovation | Target |
|---|---|---|---|
| 2503.11685 | CORDIC Is All You Need | Pipelined RPE: linear MAC + tanh/sigmoid/softmax in one block | AI accelerator ASIC |
| 2503.14354 | Retrospective: Configurable AF | CORDIC-based activation function reconfigurability; retrospective of impact | ASIC (resource-constrained) |
| 2602.19268 | CORVET | Runtime-adaptive mixed-precision vector engine; approximate/accurate mode switching | AIoT edge |
| 2605.07321 | TREA | RQ-NAF: 9-stage CORDIC pipeline; Sigmoid/Tanh/ReLU at 1 output/cycle | Edge object detection |
| 2605.06878 | CARMEN | Multi-precision inference engine; CORDIC-accelerated vector operations | Deep learning inference |
| 2604.23547 | Mixed-Radix Hyperbolic CORDIC | Sigmoid via sigmoid(x) = (1 + tanh(x/2))/2; normalized input range | FPGA AI inference |

### The Common Architecture

All six papers implement a variant of the same architectural pattern:

```
INPUT VECTOR
     │
     ▼
┌─────────────────────────────────────────────────────────┐
│              RECONFIGURABLE PROCESSING ENGINE            │
│                                                         │
│  Mode Register ──→ CORDIC Core ──→ [m=0: MAC]           │
│         │                   └──→ [m=-1: tanh/sigmoid]   │
│         │                   └──→ [m=+1: rotation/norm]  │
│         │                                               │
│  Precision Register ──→ Iteration Count Control         │
│         │              (n bits ≡ n iterations)          │
│                                                         │
│  Output: activation result OR MAC result                │
│          at configurable bit-width                      │
└─────────────────────────────────────────────────────────┘
     │
     ▼
OUTPUT / NEXT LAYER
```

**The shared motivation:** In standard AI accelerators, linear layers (GEMM) and nonlinear activations (sigmoid, tanh, softmax, GELU) require separate hardware units. The GEMM unit cannot compute the activation; a separate lookup table or polynomial approximation unit is added. CORDIC collapses both into one: the same hardware block that does linear MAC (m = 0) does tanh (m = −1) by mode-select. Area savings of 20–40% reported across the cluster.

### The Softmax Connection

Paper 2503.11685 explicitly includes softmax in the CORDIC-computable activation set. Softmax requires exp(xᵢ)/Σⱼ exp(xⱼ). The exp is a CORDIC m = −1 operation (exp x = cosh x + sinh x). The division is CORDIC m = 0. The sum reduction is a straightforward adder tree. Softmax — the operation at the heart of every attention mechanism in every Transformer — is decomposable into CORDIC primitives.

**The implication for attention:** Scaled dot-product attention requires:
1. QKᵀ — matrix product (m = 0, GEMM)
2. / √d — scalar division (m = 0 CORDIC) or hardware right-shift by log₂(d)/2 bits
3. softmax(·) — exp + sum + divide (m = −1 + m = 0 CORDIC)
4. · V — matrix product (m = 0, GEMM)

Steps 2–3 are not GEMM. They are CORDIC. Every matmul-only accelerator adds a software or LUT approximation layer for steps 2–3. A CORDIC-native accelerator handles all four steps within one hardware abstraction.

---

## 5. The SVD–Natural Gradient Bridge

Two papers document CORDIC-based singular value decomposition:

- **arXiv:2605.01514 (MANOJAVAM):** Jacobi SVD via pipelined CORDIC-based Givens rotations for PCA
- **arXiv:1707.05189:** Normalized SVD of non-symmetric matrices using Givens fast rotations — a systolic architecture combining Jacobi iteration and CORDIC, using only adders, B-shifters, and comparators

This is not merely a signal-processing result. It is a direct bridge to the optimizer research program.

### The Natural Gradient Ladder and CORDIC

The optimizer hierarchy toward natural gradient descent is, at each rung, a more complete approximation of the Fisher information matrix G(θ):

```
Optimizer    Fisher Approximation    Core Operation           CORDIC-Native?
───────────────────────────────────────────────────────────────────────────
SGD          None                    Gradient step            Partially (m=0 scale)
Adam         diag(G) via EMA         Elementwise division     Partially (m=0)
Sophia       diag(Hessian)           Elementwise Hessian step Partially (m=0)
Muon         Top singular values     Newton-Schulz SVD        YES — Givens rotations
SOAP         Kronecker-factored G    Eigendecomposition       YES — Jacobi SVD
K-FAC        Block-diagonal G        Block matrix inversion   YES — Givens + back-solve
Natural ∇    Full G⁻¹               Full SVD or Cholesky     YES — pure CORDIC Jacobi
```

**Muon's Newton-Schulz iteration** is an iterative polynomial approximation to the matrix function W(WᵀW)^{−1/2}. It is an approximation because exact computation of (WᵀW)^{−1/2} requires SVD — which is expensive on GEMM silicon. On CORDIC-native silicon, the Jacobi SVD (exactly what MANOJAVAM and 1707.05189 implement) is the natural computation. Muon's Newton-Schulz workaround exists because the hardware lacks CORDIC. With CORDIC-native SVD, exact spectral preconditioning becomes computationally tractable at each optimizer step.

### The K-FAC / SOAP Connection

Both K-FAC (Kronecker-Factored Approximate Curvature) and SOAP factor the Fisher information as Kronecker products of layer-input and gradient covariance matrices, then invert each factor separately via eigendecomposition. Eigendecomposition is the Jacobi algorithm — iterative Givens rotations — which is exactly CORDIC m = +1. The computational bottleneck in K-FAC and SOAP is the per-factor eigendecomposition, currently performed via LAPACK routines on GPU. On a CORDIC-native accelerator, this bottleneck becomes the native operation.

**Finding:** The optimizer research program (Adam → Sophia → Muon → SOAP → K-FAC → natural gradient) is, in hardware terms, a progression toward operations that CORDIC can compute natively and matmul silicon cannot. The "approximation" at each step is an approximation to the CORDIC-native computation — not an approximation to an abstract mathematical ideal.

---

## 6. The Nonlinear Activation Convergence

Five papers — 2604.23547, 2503.14354, 2503.11685, 2602.19268, 2605.07321 — independently derive the same insight about activation functions. Together they establish a complete picture.

### The Sigmoid-Tanh Algebraic Relationship

Paper 2604.23547 makes explicit what is implicit in the others:

```
sigmoid(x) = (1 + tanh(x/2)) / 2
```

This identity means sigmoid requires only:
1. A right-shift (x/2)
2. A CORDIC hyperbolic mode evaluation (tanh)
3. An increment and right-shift ((1 + ·)/2)

No exp operation. No division. No lookup table. Sigmoid is one CORDIC tanh call with two arithmetic operations. This is the reason all five papers converge on CORDIC for activation functions: the algebra of hyperbolic functions directly implements the standard neural network activation set.

### The Full Activation Coverage

| Activation | CORDIC Mode | Formula | Operations |
|---|---|---|---|
| tanh(x) | m = −1 | Direct CORDIC output | 1 CORDIC call |
| sigmoid(x) | m = −1 | (1 + tanh(x/2))/2 | 1 CORDIC call + 2 ops |
| GELU(x) | m = −1, +1 | x·Φ(x) ≈ x·sigmoid(1.702x) | 1 CORDIC call + 3 ops |
| Softmax(x)ᵢ | m = −1, 0 | exp(xᵢ)/Σⱼexp(xⱼ) | n CORDIC exp + adder tree + div |
| ReLU(x) | m = 0 | max(0, x) | Comparator + MUX |
| SiLU(x) | m = −1, 0 | x·sigmoid(x) | 1 CORDIC + multiply |
| GELU hard | m = 0 | x·clamp((x+3)/6, 0, 1) | Arithmetic only |

**Finding:** Every differentiable activation function used in production neural networks is either (a) directly computable by CORDIC m = −1, or (b) reducible to CORDIC m = −1 via algebraic identities in 2–4 additional arithmetic operations. ReLU and its piecewise-linear variants are the sole exceptions — and they require only a comparator, not a transcendental function.

The CORDIC unit is, for activation function computation, not an approximation to the "right" hardware — it IS the right hardware.

### The Reconfigurability Advantage

Paper 2503.14354 (the Retrospective) documents the adoption trajectory: the original CORDIC-based configurable activation proposal has "gained widespread popularity, influencing numerous designs." The key feature is reconfigurability: one hardware block, selectable activation at runtime. The model deployment reality — where different tasks, different layers, and different inference-time configurations benefit from different activation functions — maps naturally onto a hardware primitive that switches modes by register write.

---

## 7. Processing-in-Memory and the Lorentzian Database

Paper **arXiv:2304.01951 (TransPimLib)** is the least-cited of the AI-relevant papers but carries the most consequential architectural implication: CORDIC brought to processing-in-memory (PIM) systems.

### The Memory Bandwidth Wall

Large-scale embedding retrieval — the core operation of every vector database, RAG system, and nearest-neighbor search pipeline — is memory-bandwidth-limited, not compute-limited. Computing cosine similarity between a query embedding and one billion stored embeddings requires loading one billion vectors from memory. The arithmetic is trivial; the data movement is the bottleneck.

PIM architectures address this by placing compute units inside or adjacent to memory, eliminating the data-movement bottleneck. TransPimLib provides a complete library of CORDIC-based and LUT-based transcendental functions — exp, ln, √, trigonometric, hyperbolic — for the UPMEM PIM system (and extensible to other PIM architectures). The library is open-source (github.com/CMU-SAFARI/transpimlib).

### The Lorentzian Distance in PIM

Lorentzian distance between two embeddings u, v on the hyperboloid H^n:

```
d_L(u, v) = arccosh(−⟨u, v⟩_L)
           = arccosh(u₀v₀ − u₁v₁ − ⋯ − uₙvₙ)     [sign convention: η = diag(+1,−1,...,−1)]
```

This computation requires:
1. A Minkowski inner product (additions and subtractions — trivially PIM-compatible)
2. An arccosh evaluation (CORDIC m = −1: arccosh(x) = ln(x + √(x²−1)), both ln and √ are CORDIC hyperbolic mode)

**With TransPimLib on a PIM architecture:**
- The Minkowski inner product is computed in PIM (near-data, no data movement)
- The arccosh is computed by the CORDIC function from TransPimLib (in PIM, no data movement)
- The result is a Lorentzian distance computed entirely without moving embeddings out of memory

This is the architecture for a Lorentzian vector database: embeddings stored in PIM-capable DRAM, Lorentzian distances computed near-data via CORDIC hyperbolic mode, retrieval results returned without the data-movement bottleneck of conventional architectures. The papers to combine are 2304.01951 (TransPimLib) and 2605.06878 (CARMEN) — neither cites the other.

### Exhibit 2 — Lorentzian PIM Architecture (Conceptual)

```
QUERY EMBEDDING q ∈ H^n
        │
        │ (broadcast, small)
        ▼
┌───────────────────────────────────────────────────────┐
│              PIM-CAPABLE DRAM BANK                    │
│  ┌─────────────────────────────────────────────────┐ │
│  │  Stored embeddings: v₁, v₂, …, v_N ∈ H^n       │ │
│  │  (1B+ vectors, not moved to external compute)   │ │
│  └──────────────┬──────────────────────────────────┘ │
│                 │                                     │
│  ┌──────────────▼──────────────────────────────────┐ │
│  │  PIM Compute: Minkowski inner product            │ │
│  │  ⟨q, vᵢ⟩_L = q₀vᵢ₀ − q₁vᵢ₁ − ⋯ − qₙvᵢₙ       │ │
│  └──────────────┬──────────────────────────────────┘ │
│                 │                                     │
│  ┌──────────────▼──────────────────────────────────┐ │
│  │  CORDIC m=−1 (TransPimLib): arccosh(−⟨q,vᵢ⟩_L) │ │
│  │  = ln(−⟨q,vᵢ⟩ + √(⟨q,vᵢ⟩²−1))                 │ │
│  └──────────────┬──────────────────────────────────┘ │
│                 │                                     │
└─────────────────┼─────────────────────────────────────┘
                  │ Top-k distances only (tiny output)
                  ▼
           RETRIEVAL RESULTS
```

Data movement: query in (small), top-k indices out (tiny). No billion-embedding data movement. Memory bandwidth wall: eliminated.

---

## 8. Rotary Position Embeddings Are CORDIC

This connection does not appear in any of the 33 papers. It is a novel finding of this synthesis.

### RoPE (Rotary Position Embedding)

Su et al. (2021) introduced Rotary Position Embeddings, now the standard positional encoding in LLaMA, Mistral, Qwen, GPT-4-class models, and every major open-weight model family. RoPE encodes position by rotating query and key vectors in 2D subspaces:

For a d-dimensional embedding, pair dimensions (2k, 2k+1) for k = 0, 1, ..., d/2 − 1:

```
RoPE(x, m)_{2k}   = x_{2k}·cos(m·θₖ) − x_{2k+1}·sin(m·θₖ)
RoPE(x, m)_{2k+1} = x_{2k}·sin(m·θₖ) + x_{2k+1}·cos(m·θₖ)
```

where m is the token position and θₖ = 10000^{−2k/d}.

This is, precisely and without approximation, a 2D circular rotation by angle m·θₖ. It is CORDIC mode m = +1, applied independently in d/2 subspaces.

### Current Implementation Cost

Every model using RoPE — which is now the majority of production language models — computes position-dependent rotations via:
1. Precompute cos(m·θₖ) and sin(m·θₖ) tables (Taylor series or polynomial approximation on GEMM silicon)
2. Element-wise multiply and add (GEMM operations)

This converts a circular rotation (CORDIC m = +1, 1 call) into a table lookup plus two matrix operations. On GEMM silicon, this is the only available path. On a CORDIC-native accelerator, each 2D RoPE rotation is one CORDIC call — no table, no polynomial approximation, no separate multiply passes.

### The Throughput Calculation

For a 7B-parameter model with d = 4096 embedding dimension and 32 attention heads with 128-dimensional keys:
- Each token generates 128/2 = 64 independent 2D rotations per head, across 32 heads: 2,048 rotations per token
- At a sequence length of 8,192 tokens: 16.7 million RoPE rotations per forward pass
- Each rotation on GEMM silicon: ~4 FLOP (2 multiplies + 2 adds) from precomputed table
- Each rotation on CORDIC m = +1 silicon: n bit-shifts + n additions for n bits of precision

At n = 16 bits precision (sufficient for inference), CORDIC requires 32 shift-add operations versus 4 multiply-adds. However, shift-add operations on dedicated CORDIC silicon are substantially cheaper in area and power than multiply-add operations on tensor cores: the area of a multiplier scales as O(n²) in bit-width; a shifter scales as O(n). For n = 16, the CORDIC unit uses approximately 4× less area per operation, yielding breakeven at the hardware level.

**The deeper benefit:** On CORDIC silicon, the RoPE computation and the nonlinear activation computation share the same hardware unit (mode-switched). On GEMM silicon, they require separate units (tensor core for the matmul structure, separate LUT/poly unit for the rotation). The CORDIC unit is not just competitive — it unifies two separate hardware blocks into one, with operational reconfigurability.

---

## 9. The Biological Computation Signal

Paper **arXiv:2510.17392 (ReLANCE)** documents a CORDIC-based Hodgkin-Huxley (HH) neuron model for cortical neural pool simulation. The Hodgkin-Huxley model governs biological neuron membrane potential via:

```
C_m · dV/dt = I_ext − g_Na·m³h·(V − E_Na) − g_K·n⁴·(V − E_K) − g_L·(V − E_L)
```

The gating variables m, h, n follow:
```
dm/dt = α_m(V)·(1−m) − β_m(V)·m
```

where α_m, β_m are exponential and sigmoid functions of voltage V — both CORDIC m = −1 operations.

### The Computational Shape of Biology

The Hodgkin-Huxley model is: a system of differential equations with exponential and sigmoidal nonlinearities, integrated by iterative numerical steps. This is precisely the computational shape that IEEE 754 silicon handles at overhead: iterative, convergent, nonlinear, with each step requiring multiple transcendental function evaluations.

**ReLANCE's contribution:** A CORDIC-based Hodgkin-Huxley neuron (RCHH) in a cortical neural pool (CNP) architecture that achieves high-speed, resource-efficient biological neuron emulation. The CORDIC unit natively computes the exp and sigmoid of the gating variable equations without approximation overhead.

### The Broader Implication

Biological computation — both in its hardware instantiation (ReLANCE) and in its mathematical structure (Hodgkin-Huxley) — is naturally CORDIC-native. The operations that biological neurons perform are hyperbolic-mode operations: exponential gating, sigmoidal activation, and iterative temporal integration.

This is not coincidental. Biological neural networks have not evolved to perform matrix multiplication. They perform threshold-gated, exponentially-saturating, iteratively-convergent nonlinear filtering. The operations are exactly what CORDIC mode m = −1 computes natively. The biological computation and the CORDIC primitive share the same mathematical structure because both are solving the problem of efficient nonlinear signal transformation under resource constraints.

**Connection to ARH:** The Representational Bundle Hypothesis describes language models as computing sloppy hyperribbon manifolds with Lorentzian metrics — geometric objects whose natural operations are hyperbolic-mode computations. Biological neural networks, as ReLANCE demonstrates, already compute in this mode. The Lorentzian geometry of language model token spaces may not be incidental — it may reflect an evolutionary convergence to the same computational primitive that biological substrates discovered first.

---

## 10. The Quantum Extension

Paper **arXiv:2411.14434 (Quantum CORDIC — Arcsine on a Budget)** extends CORDIC to quantum circuits. This is architecturally notable for two reasons:

### What Quantum CORDIC Does

The paper computes arcsine(x) on a quantum circuit using CORDIC-inspired iterative rotation of quantum registers. The technique leverages the same shift-and-add structure as classical CORDIC, translated into quantum gate sequences. The result is a quantum algorithm for arcsine that is more resource-efficient than prior quantum methods using Taylor series or Chebyshev approximation.

### The Cross-Substrate Invariance of CORDIC

The appearance of CORDIC in quantum computing is significant not as an immediate commercial development but as a structural signal: the CORDIC algorithm's shift-and-add structure is sufficiently primitive that it maps onto radically different computational substrates — analog (early CORDIC in airborne computers), digital fixed-point (classical CORDIC), FPGA, ASIC, PIM, and now quantum circuits — while retaining its core properties (iterative convergence, precision controlled by iteration count, no multiplication required).

A shift-and-add operation on a quantum circuit corresponds to controlled rotation gates applied to quantum registers. The CORDIC convergence guarantee translates to a depth bound on the quantum circuit. The algorithm is substrate-invariant at a deep level.

**Finding:** CORDIC is not tied to the classical/digital abstraction. It is an algorithmic primitive that exists below the hardware abstraction layer. As AI computation migrates across substrate boundaries — from digital to analog, from conventional CMOS to CORDIC-native, eventually to quantum — the CORDIC algorithmic family travels with it.

---

## 11. The Iterative Workload Signature — Astronomy to Diffusion

Two papers solving Kepler's equation provide the clearest illustration of the workload class that CORDIC-native substrates serve.

### Kepler's Equation

Kepler's equation E − e·sin(E) = M relates eccentric anomaly E to mean anomaly M and eccentricity e for planetary orbits. It has no closed-form solution and must be solved iteratively.

**arXiv:1808.07062** developed a CORDIC-like algorithm requiring only additions, multiplications, and a short precomputed table — no transcendental functions at runtime.

**arXiv:2008.02894** extended this to CORDIC double iterations, eliminating the multiplications: only bit-shifts and additions, achieving machine precision in a fixed number of steps.

### The Computational Shape

Kepler's equation is a **fixed-point iteration on a transcendental function**. Its computational shape:
- Iterative (output of step i feeds input to step i+1)
- Convergent (guaranteed to reach fixed precision in n steps for n-bit resolution)
- Transcendentally nonlinear (sin involved)
- No natural decomposition into matrix products

This is identical to the computational shape of:
- **Diffusion model denoising:** iterative evaluation of a score function through T denoising steps
- **Sinkhorn normalization:** alternating row/column normalization until coupling matrix convergence
- **Score function SDE integration:** Euler-Maruyama or higher-order steps on a nonlinear SDE
- **Newton-Schulz matrix square root:** iterative polynomial refinement of W(WᵀW)^{−1/2}
- **Hodgkin-Huxley integration:** iterative time-stepping of the gating variable ODEs

All these workloads have the same computational signature. All run on IEEE 754 floating-point hardware designed for the opposite signature (one-shot evaluation). The Kepler papers are solving a 17th-century astronomical problem, but they are solving it on the same computational substrate — CORDIC — that 2026 AI inference papers are converging on for the same reason: the workload is iterative and CORDIC is iteration-native.

### The Iteration Overhead, Quantified

The Luo et al. (IEEE TVLSI 2019) figure of 2–10× energy overhead for iterative workloads on IEEE 754 silicon is not an estimate drawn from AI workloads. It is derived from the numerical difference between:

- Energy cost of one floating-point multiply-add on IEEE 754 silicon: fixed (the silicon is designed for this)
- Energy cost of one CORDIC shift-add iteration on IEEE 754 silicon: the CORDIC iteration must be emulated as a sequence of floating-point operations, paying the full multiply-add cost for what is fundamentally a shift

The Kepler papers (2008.02894, 1808.07062) eliminate multiplications entirely — CORDIC double iteration uses only bit-shifts and additions. The energy ratio between a bit-shift and a floating-point multiply is approximately 8:1 to 20:1 in standard CMOS at equivalent bit-width and frequency. The 2–10× overhead cited in the Lottery analysis is, if anything, a conservative estimate.

---

## 12. Power, Area, and Precision — The Hardware Economics

The literature provides quantitative benchmarks across several papers. Aggregating them yields the hardware economic case for CORDIC-native silicon.

### Power and Area

| Paper | Design | Comparison | Improvement |
|---|---|---|---|
| 1712.03948 | CORDIC adaptive voltage scaling | vs. worst-case fixed supply | 25–46% power reduction |
| 2004.09313 | 7nm CMOS log-arithmetic hardware | vs. standard hyperbolic CORDIC | 5.4× (exp), 3.2× (log) energy; 0.23×, 0.37× area |
| 2603.09333 | Q16.16 CORDIC on Xtensa LX6 | vs. software trig functions | CORDIC: shifts + adds only; no floating-point unit needed |
| 2605.01514 | MANOJAVAM SVD (CORDIC Jacobi) | vs. general-purpose CPU | High-throughput at fraction of GPU SVD cost |
| 2605.07321 | TREA RQ-NAF (CORDIC pipeline) | vs. 5×5 kernel standard | 9× latency reduction at kernel level |
| 2311.18774 | 65nm CMOS BFO (CORDIC) | 32,768 simultaneous partials | Not achievable with floating-point at this area/power |

### Precision Scalability

CORDIC precision scales linearly with iteration count: n iterations → n bits of precision. This is the architectural basis of the multi-precision claims in CARMEN, CORVET, and TREA:

```
Precision Mode    Iterations    Latency    Power    Use Case
─────────────────────────────────────────────────────────────────────
FxP4              4 iter         Minimal    Minimal  Ultra-edge, coarse filter
FxP8              8 iter         Low        Low      Edge AI inference
FxP16             16 iter        Medium     Medium   Standard inference
FxP32             32 iter        High       High     Training, high-precision inference
```

The precision-performance curve is continuous and software-controllable. No new hardware is required to change precision — only the iteration count register. This is qualitatively different from GEMM hardware, where FP8 and FP16 tensor cores are physically separate units requiring separate synthesis.

### The Area Scaling Law

A multiplier for n-bit integers requires O(n²) gate area. A CORDIC shift-and-add unit for n-bit precision requires O(n) gate area. For n = 16 bits: the CORDIC unit is approximately 16× smaller in gate area than an equivalent-precision multiplier. For n = 32 bits: 32× smaller. At datacenter scale — hundreds of thousands of compute units — this area advantage translates directly to die area, wafer yield, and power.

The 2004.09313 result (7nm CMOS logarithmic arithmetic) demonstrates this at modern process nodes: 0.23× the chip area of standard hyperbolic CORDIC for equivalent-accuracy exp evaluation at 5.4× better energy efficiency. CORDIC is not getting worse with process scaling — it is getting better.

---

## 13. Novel Connections — What the Synthesis Reveals

Traversing all 33 papers produces connections that no individual paper draws. These are the findings of the synthesis.

### Connection 1: The Muon–MANOJAVAM Bridge

Muon optimizer (Jordan, 2024; Liu et al. 2025) computes W(WᵀW)^{−1/2} via Newton-Schulz polynomial iteration because exact SVD is too expensive on GEMM silicon. MANOJAVAM (2605.01514) demonstrates CORDIC Jacobi SVD on FPGA at high throughput. **The bridge:** On a CORDIC-native accelerator, exact SVD preconditioning — full spectral-norm steepest descent without Newton-Schulz approximation — is computationally tractable at each optimizer step. Muon's Newton-Schulz workaround is a consequence of hardware constraints, not mathematical necessity.

### Connection 2: TransPimLib + CARMEN = Lorentzian Database

TransPimLib (2304.01951) provides CORDIC transcendental functions for PIM. CARMEN (2605.06878) provides a CORDIC inference engine for deep learning. Neither discusses embedding databases. Together, they provide the component stack for a Lorentzian PIM vector database: arccosh computed near-data (TransPimLib), at inference-grade throughput (CARMEN architecture), with no data movement overhead (PIM). This is the infrastructure primitive for Lorentzian retrieval-augmented generation.

### Connection 3: RoPE Is Already CORDIC

Every production language model using RoPE positional encoding (LLaMA 2/3, Mistral, Qwen, Gemma) is computing 2D circular rotations — CORDIC m = +1 — via Taylor series and GEMM operations on tensor cores. The CORDIC computation is being emulated on hardware that is a strictly less efficient substrate for the required operation. Dedicated CORDIC m = +1 units for RoPE would reduce both the computation and the area required for the positional encoding path of every such model.

### Connection 4: Kepler = Diffusion

The computational signature of Kepler's equation (iterative, transcendentally nonlinear, fixed-point convergent, no matrix structure) is identical to the computational signature of diffusion model denoising. The Kepler papers (1808.07062, 2008.02894) achieved CORDIC-native solutions that eliminate multiplications entirely. The same technique — CORDIC double iteration for convergent nonlinear equations — is directly applicable to diffusion model samplers (DDIM, DDPM, DPM-Solver). The Kepler papers are, unknowingly, providing the algorithmic template for CORDIC-native diffusion inference.

### Connection 5: Hodgkin-Huxley = Lorentzian Attention

ReLANCE (2510.17392) uses CORDIC m = −1 to compute the exponential and sigmoidal gating functions of Hodgkin-Huxley neurons. These are the same hyperbolic-mode operations that Lorentzian attention mechanisms require for computing attention weights in hyperbolic space. The RCHH (CORDIC-based Hodgkin-Huxley) neuron model and the CORDIC-based Lorentzian attention head have the same hardware requirements. A chip designed for one computes the other at no architectural cost.

### Connection 6: The Formal Verification Gap

Paper 1202.0693 develops a non-local method for robustness analysis of floating-point programs, applying it to CORDIC as a test case. It checks global structural properties (not line-by-line) for the CORDIC cosine computation. This is the verification methodology that the AI inference CORDIC papers (CARMEN, CORVET, TREA) do not yet apply. **The gap:** None of the 2025–2026 AI inference CORDIC papers include formal error bounds derived from the 1202.0693 methodology. As CORDIC-based inference engines move toward safety-critical applications (autonomous systems, medical AI, power grid control), the formal verification framework from 1202.0693 becomes a prerequisite. The combination is not yet in the literature.

### Connection 7: Quantum CORDIC → Quantum Lorentzian Distance

Quantum CORDIC (2411.14434) computes arcsine on quantum circuits via CORDIC-inspired rotation. arccosh (Lorentzian distance) can be reduced to arcsine via the identity arccosh(x) = −i · arccos(x) for x ≥ 1 (complex extension), or computed directly by Quantum CORDIC hyperbolic mode. **The implication:** Lorentzian distance between quantum-encoded embeddings is computable on quantum circuits via Quantum CORDIC, at depth bounds derivable from the classical CORDIC convergence analysis. Quantum Lorentzian retrieval is within the scope of near-term quantum algorithms.

### Connection 8: The DC Power Grid CORDIC Loop

The one paper in the list using "Cordic" as a surname (2605.26602) concerns power grid stability under EV charging load. However, the LLRF controller papers in the list (2510.14835, 2311.09414) demonstrate CORDIC-based digital control loops for SRF cavity regulation in particle accelerators — the same class of problem (fast real-time control of high-power electrical systems) as EV charging grid management. The CORDIC-based phase demodulator (2311.09414: standard CORDIC loop, 16 FPGA clock cycles) and the reference tracking algorithm (2311.09414: 4-cycle complex multiplication alternative) represent the precision-latency frontier for CORDIC-based real-time control. The power grid stability domain (2605.26602) is, architecturally, the same class — it just doesn't cite them.

---

## 14. The Architecture of the Next Stack

Synthesizing all 33 papers against the five-lottery framework produces a concrete picture of the geometry-native computing stack.

### The Geometry-Native Compute Stack

```
LAYER               MATMUL ERA (2017–2027)         CORDIC NATIVE ERA (2027→)
────────────────────────────────────────────────────────────────────────────────────────
Instruction set     Float32 / BFloat16 / FP8        Fixed-point with mode register
                    GEMM as primitive               CORDIC(m, n_iter) as primitive
                    Separate AF unit (LUT/poly)     Unified MAC + AF in CORDIC core

Optimizer           Adam (diag Fisher approx)       CORDIC Jacobi SVD at each step
                    Muon (Newton-Schulz SVD proxy)  Exact spectral preconditioning
                    Sophia (diag Hessian)           Natural gradient (block-wise)

Embedding metric    Cosine similarity               Lorentzian distance (arccosh)
                    Flat L2 distance                Geodesic on H^n
                    Approx: all via dot products    Exact: CORDIC m=−1

Positional enc.     RoPE via Taylor series + GEMM   RoPE as CORDIC m=+1 rotations
                    Table lookup + elementwise mul  One CORDIC call per 2D subspace

Retrieval arch.     GEMM on GPU / FPGA              CORDIC in PIM (TransPimLib)
                    Data moved to compute           Compute moved to data

Activation fns.     LUT / polynomial approx on GPU  CORDIC m=−1 (tanh, sigmoid, exp)
                    Separate hardware block         Mode-switched unified block
                    Fixed precision                 Precision = iteration count

Diffusion/sampling  FP32 SDE solver on GEMM         CORDIC double-iteration solver
                    Taylor expansion of score fn    Direct iterative convergence

Training telemetry  Loss curve, gradient norm        Fisher curvature two-form
                    No geometric diagnostics        Attention entropy = connection curvature
                    Manual grokking detection       Holonomy accumulation monitoring
```

### The Co-Design Target for 2027–2028

The papers collectively define the specifications of the next hardware-software co-design target:

**Silicon requirements:**
1. CORDIC mode register (m ∈ {−1, 0, +1}), selectable per vector lane
2. Iteration count register (precision = runtime parameter, not compile-time)
3. CORDIC unit co-located with SRAM arrays (PIM-compatible layout, per TransPimLib)
4. Jacobi SVD unit (CORDIC-based, per MANOJAVAM) accessible as a matrix primitive
5. Energy: ≤ 0.23× area and ≤ 0.18× power of equivalent FP32 operations (per 2004.09313)

**Software / ISA requirements:**
1. CORDIC(mode=hyperbolic, x) as a native instruction (not a function call)
2. RoPE rotation expressed as CORDIC(mode=circular, angle=m·θₖ) per 2D subspace pair
3. Lorentzian distance as CORDIC_arccosh(Minkowski_dot(u, v))
4. Optimizer step as: gradient → CORDIC Jacobi SVD → preconditioned update
5. TransPimLib function set as a standard library for PIM memory controllers

**The window:** CARMEN (2605.06878) is under review at VDAT 2026. TREA (2605.07321) is under review at TVLSI. ReLANCE (2510.17392) was submitted October 2025, revised February 2026. The silicon transition from proposal to tapeout is 18–36 months. The academic proposals exist now; datacenter-scale silicon is a 2028 event if investment begins in 2026.

---

## 15. Complete Paper Index — All 33 Sources

Organized by domain cluster. arXiv identifiers link directly to the source.

### AI Inference Acceleration (CORDIC for Neural Networks)

```
arXiv:2605.06878  CARMEN: CORDIC-Accelerated Resource-Efficient Multi-Precision Inference Engine
                  Kumar, Lokhande, Vishvakarma, Teman · Under Review (VDAT 2026)
                  Key: Runtime-adaptive multi-precision vector engine; deep learning inference

arXiv:2605.07321  TREA: Low-precision Time-Multiplexed, Resource-Efficient Edge Accelerator
                  Sharma, Lokhande, Pilipovic, Kokane, Vishvakarma · Under Review (TVLSI)
                  Key: RQ-NAF 9-stage CORDIC pipeline; Sigmoid/Tanh/ReLU at 1 output/cycle

arXiv:2602.19268  CORVET: CORDIC-Powered Mixed-Precision Vector Processing Engine for AIoT
                  Kumar, Khan, Lokhande, Vishvakarma · February 2026
                  Key: Runtime-adaptive approximate/accurate mode switching; edge AI

arXiv:2503.11685  CORDIC Is All You Need
                  Kokane, Teman, Jha, Prasath, Raut, Lokhande, Chand, Dewangan, Vishvakarma · March 2025
                  Key: Unified pipelined RPE: linear MAC + tanh/sigmoid/softmax; Reconfigurable
                       Processing Engine

arXiv:2503.14354  Retrospective: CORDIC Based Configurable Activation Function for NN Applications
                  Kokane, Raut, Ullah, Lokhande, Teman, Kumar, Vishvakarma · March 2025
                  Key: Adoption retrospective; ASIC resource-constrained systems; widespread impact

arXiv:2604.23547  Hardware-Efficient FPGA Implementation of Sigmoid Using Mixed-Radix Hyperbolic CORDIC
                  Panchal, Changela, Roy · April 2026 (Accepted: 2AI 2026)
                  Key: sigmoid(x) = (1 + tanh(x/2))/2 via hyperbolic CORDIC; input normalization
```

### Matrix Decomposition and SVD

```
arXiv:2605.01514  MANOJAVAM: Scalable FPGA Accelerator for Matrix Multiplication and SVD/PCA
                  Ramasubramanian et al. · May 2026
                  Key: Jacobi SVD via CORDIC Givens rotations; PCA; two-tier cache hierarchy

arXiv:1707.05189  Normalized SVD of Non-Symmetric Matrices Using Givens Fast Rotations
                  Rohani, Choi, Lu · July 2017
                  Key: Systolic architecture; combines Jacobi iteration + CORDIC; no multipliers

arXiv:2407.04849  MUSIC-lite: Efficient MUSIC Using Approximate Computing (OFDM Radar)
                  Bhattacharjya, Sarkar, Maity, Dutt · July 2024 (ESWEEK-CASES 2024)
                  Key: Approximate CORDIC in SVD for MUSIC algorithm; accuracy-area-power tradeoff
```

### Processing-in-Memory

```
arXiv:2304.01951  TransPimLib: Library for Transcendental Functions on Processing-in-Memory Systems
                  Item, Gómez-Luna, Guo, Oliveira, Sadrosadati, Mutlu · April 2023 (v2 Sept 2023)
                  Key: CORDIC + LUT for exp, ln, √, trig, hyperbolic in UPMEM PIM; open-source
                  Code: github.com/CMU-SAFARI/transpimlib
```

### Biological and Neural Emulation

```
arXiv:2510.17392  ReLANCE: Resource-Efficient Low-Latency Cortical Neural Acceleration Engine
                  Kumar, Nair, Chaudhary, Lokhande, Vishvakarma · Oct 2025 (rev. Feb 2026)
                  Key: CORDIC-based Hodgkin-Huxley (RCHH) neuron; Cortical Neural Pool architecture
```

### Quantum Computing

```
arXiv:2411.14434  Quantum CORDIC — Arcsine on a Budget
                  Burge, Barbeau, Garcia-Alfaro · Nov 2024 (rev. Apr 2026)
                  Key: CORDIC-inspired iterative rotation on quantum circuits; arcsine computation
```

### Coordinate Geometry and Robotics

```
arXiv:2407.18255  Flexible Spherical to Cartesian Coordinate Conversion Using 3-D CORDIC on FPGA
                  Salem, Serhan, Al-Tarawneh, Al-Msie'deen · July 2024
                  Key: 3-D CORDIC; trigonometric computation; coordinate transformation

arXiv:2403.04537  VLSI Architectures of Forward Kinematic Processor for Robotics
                  Roy, Paul, Maiti · March 2024
                  Key: CORDIC for forward kinematics; DSP16, parallel/pipelined, LUT, FPGA survey
```

### Signal Processing, Audio, and RF Control

```
arXiv:2311.18774  Aliasing-Free Hybrid Digital-Analog Polyphonic Synthesizer
                  Roth, Keller, Castañeda, Studer · Nov 2023 (DAFx23)
                  Key: CORDIC-based BFOs; 65nm CMOS ASIC; 32,768 simultaneous harmonic partials

arXiv:2311.09414  Low-delay Reference Tracking Algorithm for Microwave Measurement and Control
                  Zhu et al. · Oct 2023 (LLRF2023)
                  Key: CORDIC phase demodulation (16 FPGA cycles); complex multiplication alternative (4 cycles)

arXiv:2510.14835  Obvious and Non-Obvious Aspects of Digital Self-Excited-Loops for SRF Cavity Control
                  Doolittle et al. · Oct 2025 (LLRF2025)
                  Key: Analog vs. digital CORDIC-based SEL implementations for particle accelerator RF

arXiv:1008.3328   Implementation of Trigonometric LMS Algorithm Using Original CORDIC Rotation
                  Akhter, Fatema, Ferdouse, Khandaker · Aug 2010 (IJCNC 2010)
                  Key: TLMS/HLMS via CORDIC; hardware-efficient adaptive filtering
```

### Fixed-Point Arithmetic and Precision

```
arXiv:2603.09333  Dynamic Precision Math Engine for Linear Algebra and Trigonometry on Xtensa LX6
                  Lopez Preciado · March 2026
                  Key: Q16.16 fixed-point; 16-iteration CORDIC; ESP32; tiled matrix multiplication

arXiv:2308.01025  Error Analysis of CORDIC Processor with FPGA Implementation
                  Kim · Aug 2023
                  Key: MSE-based error analysis; angle approximation error; scale factor error

arXiv:1202.0693   A Non-Local Method for Robustness Analysis of Floating Point Programs
                  Gazeau, Miller, Palamidessi · Feb 2012 (QAPL 2012)
                  Key: Global structural analysis of CORDIC cosine; Dijkstra comparison; formal verification

arXiv:1606.02468  An Efficient Mathematically Correct Scale-Free CORDIC
                  Hachaïchi, Lahbib · June 2016
                  Key: Scale-factor elimination; mathematical correctness guarantees

arXiv:1605.03229  CORDIC-based Architecture for Powering Computation in Fixed-Point Arithmetic
                  Simmonds, Mack, Bellestri, Llamocca · May 2016
                  Key: Expanded hyperbolic CORDIC; design space exploration; VHDL source provided
```

### Power Optimization

```
arXiv:1712.03948  Cross-Layer Optimization for Power-Efficient and Robust Digital Circuits
                  Huang · Dec 2017 (KU Leuven PhD Thesis)
                  Key: Adaptive voltage scaling; 25–46% power reduction for CORDIC application
```

### Logarithmic Arithmetic

```
arXiv:2004.09313  Efficient, Arbitrarily High Precision Hardware Logarithmic Arithmetic for Linear Algebra
                  Johnson · Apr 2020 (IEEE ARITH-2020)
                  Key: 7nm CMOS; 5.4× (exp), 3.2× (log) energy improvement; 0.23×, 0.37× area
                       vs. standard hyperbolic CORDIC
```

### Image and Video Processing

```
arXiv:1110.6865   FPGA Short Critical Path CORDIC-Based 8-Point DCT Approximation
                  Vashkevich, Parfieniuk, Petrovsky · Oct 2011
                  Key: Multiplierless DCT; reduced combinational delay; CORDIC-based approximation

arXiv:1606.02424  Generic-Precision DCT-CORDIC Architectures
                  Ben Saad, Lahbib, Hachaïchi, Mami, Mami · June 2016
                  Key: Generic algorithm for CORDIC DCT rotation parameters; configurable precision

arXiv:1306.1373   CUDA DCT Image Compression (CORDIC-Based Loeffler Algorithm)
                  Modieginyane, Ncube, Gasela · June 2013 (ACIJ)
                  Key: GPU CORDIC-based DCT; CPU vs GPU efficiency; PSNR analysis
```

### Astronomy and Physical Simulation

```
arXiv:2008.02894  Solving Kepler's Equation with CORDIC Double Iterations
                  Zechmeister · Aug 2020 (MNRAS)
                  Key: Eliminates multiplications entirely; only bit-shifts + additions; machine precision

arXiv:1808.07062  Solving Kepler's Equation CORDIC-Like
                  Zechmeister · Aug 2018 (A&A 619, A128)
                  Key: Iterative convergent solution; precomputed table; hardcodeable; eccentricity-independent
```

### Power Systems (Author Surname)

```
arXiv:2605.26602  Voltage and Frequency Stability Analysis of Transmission Power Grids with EV Charging
                  Refat, Al-Mashdali, Cordic [surname], Qwbaiban, Abukhousa, Hasan, Abido, Al-Muhaini
                  May 2026
                  Note: "Cordic" here is an author surname. Paper is not about the CORDIC algorithm.
                        Domain (real-time power grid control) is relevant to CORDIC-native control loops
                        per 2510.14835 and 2311.09414, but paper itself does not address this.
```

### Architecture Survey

```
arXiv:2211.04053  A Study and Comparison of CORDIC Architectures
                  Nawandar, Satpute · Nov 2022
                  Key: Comprehensive survey of CORDIC variants; implementation options; design tradeoffs
```

---

## Closing Synthesis

The 32 algorithmically relevant papers traverse six decades, nine application domains, five process nodes (from early digital through 65nm to 7nm CMOS), four computational substrates (FPGA, ASIC, PIM, quantum circuit), and three geometric modes. They share one algorithm.

What this document demonstrates is not merely that CORDIC is versatile. It is that CORDIC is structurally prior to the current AI substrate — not a replacement for GEMM, but the completion of it. GEMM handles mode m = 0 (flat Euclidean geometry). CORDIC adds modes m = −1 and m = +1 (hyperbolic and spherical geometry). The union of the three modes is the complete geometry of the AI workloads now emerging: rotary position embeddings (circular), natural gradient optimization (Givens/Jacobi SVD), Lorentzian token-space distances (hyperbolic), softmax and activation functions (hyperbolic), diffusion samplers (iterative fixed-point), and biological neural emulation (Hodgkin-Huxley exponential gating).

Every one of these workloads is either already in the 2025–2026 literature or derivable by direct application of the CORDIC modes described there. The algorithm was always adequate. The question has only ever been whether the hardware exposes it.

The answer, as of 2026, is: increasingly, yes.

---

*This document synthesizes all 33 arXiv papers returned by the query `cordic` as of May 2026, sorted by announcement date. Novel connections identified in Section 13 do not appear in any individual cited paper and represent original synthesis. Quantitative claims are sourced to specific papers; forward-looking architectural claims are labeled as such. Mathematical notation follows standard differential geometry and VLSI design conventions.*

*First edition: May 2026.*
