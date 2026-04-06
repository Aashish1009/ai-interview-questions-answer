---

### Question 27: What is the difference between dense and sparse models?

#### 1. INTUITIVE EXPLANATION

**Dense models:** Every parameter gets used for every input (like a full grid of neurons)

**Sparse models:** Only some parameters get used, depending on the input (like selective activation)

**Analogy:**
- Dense: Hiring 100 workers, all work on every job
- Sparse: Hiring 100 workers, but only 10 work on each job (depends on job type)

**Benefits of sparse:**
- ✅ Faster inference (fewer computations)
- ✅ Better scaling (more parameters for same compute)
- ❌ Training complexity (routing decisions, load balancing)
- ❌ Less research maturity (denser models more understood)

Dense models are standard in most architectures (GPT, BERT, LLaMA).
Sparse models are emerging (Mixtral, GShard).

#### 2. FORMAL TECHNICAL EXPLANATION

**Dense model:**

```
Output = f(x) = layer_1(layer_2(...(layer_n(x))))

All layers active for all inputs
Computation: O(parameters × 1) = O(parameters)
Memory: O(parameters)
```

**Sparse model:**

```
Output = Σ mask_k × expert_k(x)

Where mask_k is 0 or 1 (expert k active or not)
Only active experts compute
Computation: O(active_parameters)
Memory: O(total_parameters) [still need to load unused experts]
```

**Types of sparsity:**

1. **Structured sparsity** (MoE):
   - Remove entire layers/experts
   - Easy to implement
   - Example: Mixtral (top-2 of 8 experts)

2. **Unstructured sparsity**:
   - Remove individual neurons
   - Hard to implement efficiently
   - Needs special hardware

3. **Dynamic sparsity**:
   - Different inputs use different subsets
   - Routing based on input
   - Example: MoE with learned routing

4. **Static sparsity**:
   - Same sparse pattern for all inputs
   - Can optimize once, use everywhere
   - Example: Pruned models

**Comparison:**

| | Dense | Sparse |
|---|---|---|
| **Compute** | All params | Active params only |
| **Memory (weights)** | O(N) | O(N) but load all |
| **Memory (activations)** | O(N) | O(N/k) |
| **Inference speed** | 1x | k/x (if k experts active, k total) |
| **Training** | Simple | Complex (routing, balancing) |
| **Parameter efficiency** | OK | Better (more params, same compute) |

#### 3. STEP-BY-STEP WORKING

**Comparison: Dense vs Sparse on same task**

Task: Answer questions

Dense model (12B params):
```
Input: "What is 2+2?"
  ↓
Layer 1 (12B): Process input (all params active)
  ↓
Layer 2 (12B): Process (all params active)
  ↓
Layer 3 (12B): Process (all params active)
  ↓
Output: "4"

Compute: 12B × 3 layers = 36B FLOPs
Time: 1.0x (baseline)
```

Sparse model (8 experts × 7B = 56B params total):
```
Input: "What is 2+2?"
  ↓
Router: Select top-2 experts
  - Expert 1 (Math): 0.6 probability
  - Expert 5 (Reasoning): 0.4 probability
  ↓
Layer 1: Expert_1(x) × 0.6 + Expert_5(x) × 0.4
  Active: 2 × 7B params
  Compute: 2 × 7B = 14B FLOPs
  ↓
Layer 2: Expert_1(x) × 0.6 + Expert_5(x) × 0.4
  Active: 2 × 7B params
  Compute: 14B FLOPs
  ↓
Layer 3: Expert_1(x) × 0.6 + Expert_5(x) × 0.4
  Active: 2 × 7B params
  Compute: 14B FLOPs
  ↓
Output: "4"

Compute: 14B + 14B + 14B = 42B FLOPs
  vs Dense: 36B FLOPs
  
Wait, more FLOPs? Why choose sparse?

Answer: Training FLOPs different from inference
- Sparse trains different experts for different inputs
- Experts specialize → better quality with fewer params
- At scale, quality advantage outweighs FLOPs
- Also: parallelization benefits
```

#### 4. DIAGRAM

```
DENSE MODEL:

Input
  ↓
[Layer 1] ← all params active
  ↓
[Layer 2] ← all params active
  ↓
[Layer 3] ← all params active
  ↓
Output

All paths active, every computation needed


SPARSE MODEL (MoE):

Input
  ↓
[Router] ← selects experts
  ↓
Expert 1 (active) ─┐
Expert 2 (inactive) ├─ [Sum] ← only active experts
Expert 3 (inactive) ┤     compute
Expert 4 (active) ──┘
  ↓
[Layer 1, 2, 3 repeated with same routing]
  ↓
Output

Only selected experts active at each step
```

#### 5. PRACTICAL EXAMPLE

**Dense LLaMA-70B vs Sparse Mixtral-8×7B:**

Dense LLaMA-70B:
```
Parameters: 70B
Inference compute: 140B FLOPs per token (70B × 2)
  [multiply factor 2: embed + predict]
Speed: 1x (baseline)
Quality: Benchmark score 80/100
```

Sparse Mixtral-8×7B:
```
Parameters: 56B total (8 experts × 7B)
Active per token: 14B (2 experts active)
Inference compute: 28B FLOPs per token
Speed: 5x faster than LLaMA-70B
Quality: Benchmark score 82/100 (better!)

Why better with fewer FLOPs:
- Expert specialization
- More diverse knowledge paths
- Better scaling laws
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand difference between weight memory and compute?
- Can you discuss trade-offs?
- Do you know when sparse is beneficial?

**Common mistakes:**
- Thinking sparse models use less memory (they don't, must load all experts)
- Saying sparse is always faster (only at inference, training complex)
- Confusing sparse with quantization (different techniques)
- Not understanding routing overhead

**How to stand out:**
- Explain that sparse trades training complexity for inference efficiency
- Discuss that routing adds overhead (computation + gradients)
- Mention that sparse scaling laws are better than dense
- Reference that Mixtral showed sparse can outperform dense
- Note that sparse requires careful load balancing

#### 7. FOLLOW-UP QUESTIONS

1. "Sparse models load all experts in memory. For inference, is sparse or dense better if memory is the bottleneck?"

2. "Can you take a dense model and prune it to make it sparse? Or must you train sparse from start?"

3. "Does dynamic routing (different experts per input) help with generalization or hurt it?"

---

### Question 28: What is Flash Attention?

#### 1. INTUITIVE EXPLANATION

Flash Attention is a clever way to compute attention faster without changing the algorithm.

Normal attention: Computes QK^T (big matrix), then applies softmax, then uses it.

Flash Attention: Breaks QK^T into smaller blocks, computes softmax in blocks, saves memory without changing results.

**Why it matters:**
- 10x faster wall-clock time
- 2-3x less memory usage
- Same exact results (no approximation)
- Works with any attention variant

**Analogy:**
- Normal: Go to library, print all books, read, find what you need
- Flash: Go to library section by section, process locally, collect results

#### 2. FORMAL TECHNICAL EXPLANATION

**Standard attention:**

```
S = Q K^T / √d_k  [n × n matrix]
P = softmax(S)    [n × n matrix]
O = P V           [n × d]

Memory: O(n²d) to store S and P
```

**Flash Attention:** Tiling + recomputation

```
Block QK^T computation:
- Q shape: [n, d]
- K shape: [n, d]
- But we can't fit n×n matrix in fast memory
- Solution: Process in blocks of size m × m

For i = 1 to n/m:
  For j = 1 to n/m:
    S_ij = Q[i×m:(i+1)×m] × K[j×m:(j+1)×m]^T
    P_ij = softmax(S_ij + mask_ij)
    O_ij = P_ij × V[j×m:(j+1)×m]

Careful numerics:
- Softmax numerically stable with max normalization
- Recompute S and P instead of storing
- Use log-space for stability
```

**The key insight:**

```
softmax(QK^T) = softmax([S_block1, S_block2, ...])

Can't be computed block-wise normally:
  softmax([a, b]) ≠ [softmax(a), softmax(b)]
  
But CAN be computed with online softmax:
  max_val = max(S_block1_max, S_block2_max, ...)
  Normalize all blocks by global max
  Compute softmax
  
Result: Same as full softmax, but computed efficiently!
```

**Complexity improvement:**

```
Standard attention:
  Time: O(n² d)
  Memory: O(n² + nd) ← O(n²) for storing S and P matrices

Flash Attention:
  Time: O(n² d) ← same time
  Memory: O(nd) ← no O(n²) matrices
  
Practical impact:
  Memory wall: Standard is memory-bound (large n²)
  Flash: Compute-bound (better GPU utilization)
  Wall-clock speedup: 4-10x depending on hardware
```

#### 3. STEP-BY-STEP WORKING

**Example: FlashAttention on a 4x4 attention matrix**

```
Q shape: [4, d]
K shape: [4, d]
V shape: [4, d]
Block size: 2×2

Standard approach:
  QK^T = [[q1·k1, q1·k2, q1·k3, q1·k4],
           [q2·k1, q2·k2, q2·k3, q2·k4],
           [q3·k1, q3·k2, q3·k3, q3·k4],
           [q4·k1, q4·k2, q4·k3, q4·k4]]  ← store all 16 values in fast memory
  
  Apply softmax row-by-row
  Multiply by V
  (Memory: O(16) ← n²)

Flash Attention approach:
  Block 1 (q1,q2 × k1,k2):
    S_11 = [[q1·k1, q1·k2],
            [q2·k1, q2·k2]]
    max_1 = max(S_11) = q2·k2
    P_11 = softmax(S_11 - max_1) = [[0.1, 0.9], [0.05, 0.95]]
    O_1_v1 = 0.1×v1 + 0.9×v2  (q1 with k1,k2)
    O_2_v1 = 0.05×v1 + 0.95×v2 (q2 with k1,k2)
    
  Block 2 (q1,q2 × k3,k4):
    S_12 = [[q1·k3, q1·k4],
            [q2·k3, q2·k4]]
    max_2 = max(S_12) = q2·k4
    P_12 = softmax(S_12 - max_2) = [[0.2, 0.8], [0.15, 0.85]]
    O_1_v2 = 0.2×v3 + 0.8×v4  (q1 with k3,k4)
    O_2_v2 = 0.15×v3 + 0.85×v4 (q2 with k3,k4)
    
  Combine blocks with online softmax:
    global_max = max(max_1, max_2)
    Rescale all probabilities
    Final output matches standard exactly!
    (Memory: O(4) ← block size, not n²)
```

#### 4. DIAGRAM

```
STANDARD ATTENTION:

Q [n, d]  K [n, d]  V [n, d]
    ↓          ↓
    └──→ QK^T ←─┘
         [n × n] ← store this big matrix!
           ↓
         softmax
           ↓
         [n × n] × V
           ↓
           O


FLASH ATTENTION:

Q [n,d]  K [n,d]  V [n,d]
   ↓       ↓        ↓
 
[Block Q₁] [Block K₁] [Block V₁]
    ↓          ↓           ↓
  Block QK^T (small!)  → softmax → Output
    ↓
[Block Q₂] [Block K₂] [Block V₂]
    ↓          ↓           ↓
  Block QK^T (small!)  → softmax → Output
    ↓
  Combine with online softmax
    ↓
  Same result, way less memory!
```

#### 5. PRACTICAL EXAMPLE

**GPT-4 inference with/without Flash Attention:**

Generating 1000-token response on A100 GPU:

Without Flash Attention:
```
Attention memory for context (4K):
  S matrix: [4K × 4K × float32] = 64 GB
  P matrix: [4K × 4K × float32] = 64 GB
  Total: 128 GB needed

A100 memory: 80 GB (OOM!)
Solution: Spill to CPU memory, 100x slower
Result: Can't run efficiently
```

With Flash Attention:
```
Block size: 128×128
S block: [128 × 128 × float32] = 64 KB
P block: [128 × 128 × float32] = 64 KB
Recompute instead of store: Zero overhead

A100 memory: Uses 20 GB (plenty!)
Result: 4x faster, within memory budget
```

**Real benchmark:**

```
Model: GPT-3 (2.7B params)
Sequence length: 2048 tokens

Without Flash Attention:
  Latency: 450ms per token
  Memory: OOM on A100 (80 GB)

With Flash Attention:
  Latency: 95ms per token (4.7x faster!)
  Memory: 45 GB (works!)
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand the memory vs. compute bottleneck?
- Can you explain why Flash Attention is fast?
- Do you know the trade-offs?

**Common mistakes:**
- Saying Flash Attention is "approximate" (it's exact)
- Thinking it changes the algorithm (it doesn't)
- Not understanding online softmax necessity
- Confusing with attention pruning/approximation

**How to stand out:**
- Explain memory layout optimization (GPU memory hierarchy)
- Discuss IO-aware algorithms
- Mention that Flash Attention enables longer contexts
- Reference that newer models (GPT-4, LLaMA) use Flash Attention
- Note that this is implementation, not algorithmic improvement

#### 7. FOLLOW-UP QUESTIONS

1. "Flash Attention improves memory, not computation. How does this improve wall-clock latency?"

2. "For very long contexts (1M tokens), is Flash Attention enough or do you need sparse attention?"

3. "Can you combine Flash Attention with other optimizations like KV cache or quantization?"

---

### Question 29: What is Grouped-Query Attention (GQA), and how does it differ from Multi-Head Attention (MHA)?

#### 1. INTUITIVE EXPLANATION

Multi-Head Attention (MHA): Each head has its own Query, Key, Value
- 12 heads → 12 different Q, K, V projections
- Rich but expensive

Grouped-Query Attention (GQA): Groups of heads share the same Key and Value
- 12 heads, 6 KV heads → 6 different K, V (shared across pairs)
- Cheaper, almost as good

**Analogy:**
- MHA: Every student gets their own textbook (rich but wasteful)
- GQA: 2 students share one textbook (still learn well, save money)

#### 2. FORMAL TECHNICAL EXPLANATION

**Multi-Head Attention:**

```
For each head h = 1 to num_heads:
  Q_h = x W_q^h
  K_h = x W_k^h
  V_h = x W_v^h
  
  head_h = softmax(Q_h K_h^T) V_h

Output = Concat([head_1, ..., head_h]) W_o
```

Parameters: num_heads × (W_q + W_k + W_v)

**Grouped-Query Attention:**

```
For each query head h = 1 to num_query_heads:
  Q_h = x W_q^h (unique per query head)
  
For each kv group g = 1 to num_kv_heads:
  K_g = x W_k^g (shared among query heads)
  V_g = x W_v^g (shared among query heads)

For each head h:
  kv_group = h // (num_query_heads / num_kv_heads)
  head_h = softmax(Q_h K_{kv_group}^T) V_{kv_group}

Output = Concat([head_1, ..., head_h]) W_o
```

Parameters: num_query_heads × W_q + num_kv_heads × (W_k + W_v)

**Example with 12 query heads, 2 kv heads:**

```
MHA (all independent):
  Q: 12 projections
  K: 12 projections
  V: 12 projections
  Total: 36 projections

GQA (shared K,V):
  Q: 12 projections
  K: 2 projections (shared among groups)
  V: 2 projections (shared among groups)
  Total: 16 projections
  
Reduction: 16/36 ≈ 45% (smaller)
```

**KV cache impact:**

MHA with 12 heads, seq_len=4K:
```
K cache: [12 heads × 4K seq × 64 dim × 2 bytes] = 6.1 MB per layer
V cache: [12 heads × 4K seq × 64 dim × 2 bytes] = 6.1 MB per layer
```

GQA with 12 query heads, 2 kv heads:
```
K cache: [2 heads × 4K seq × 64 dim × 2 bytes] = 1 MB per layer (5.6x smaller!)
V cache: [2 heads × 4K seq × 64 dim × 2 bytes] = 1 MB per layer
```

#### 3. STEP-BY-STEP WORKING

**Example: Attention with MHA vs GQA**

Input: "The cat sat" (3 tokens)
MHA: 12 query heads, 12 kv heads
GQA: 12 query heads, 2 kv heads

```
MHA Computation:

Head 1:
  Q_1 = input × W_q^1  [3 tokens, 64 dim]
  K_1 = input × W_k^1  [3 tokens, 64 dim]
  V_1 = input × W_v^1  [3 tokens, 64 dim]
  head_1 = softmax(Q_1 K_1^T) V_1

Head 2:
  Q_2 = input × W_q^2
  K_2 = input × W_k^2  (different from K_1!)
  V_2 = input × W_v^2  (different from V_1!)
  head_2 = softmax(Q_2 K_2^T) V_2

... repeat for heads 3-12
Total: 12 different (Q, K, V) computations


GQA Computation:

Query Group 1 (heads 1-6):
  Q_1, Q_2, Q_3, Q_4, Q_5, Q_6 = 6 unique queries
  K_1 = input × W_k^1  (shared among heads 1-6)
  V_1 = input × W_v^1  (shared among heads 1-6)
  
  head_1 = softmax(Q_1 K_1^T) V_1
  head_2 = softmax(Q_2 K_1^T) V_1  ← uses same K_1, V_1
  head_3 = softmax(Q_3 K_1^T) V_1
  ... (Q unique, K and V shared)

Query Group 2 (heads 7-12):
  Q_7, Q_8, Q_9, Q_10, Q_11, Q_12 = 6 unique queries
  K_2 = input × W_k^2  (shared among heads 7-12)
  V_2 = input × W_v^2
  
  head_7 = softmax(Q_7 K_2^T) V_2
  head_8 = softmax(Q_8 K_2^T) V_2  ← uses same K_2, V_2
  ...

Total: 12 queries, but only 2 key/value pairs
Computation: fewer K and V projections
```

#### 4. DIAGRAM

```
MULTI-HEAD ATTENTION:

Input
  ↓
[Q_1, Q_2, ..., Q_12] ← 12 unique queries
[K_1, K_2, ..., K_12] ← 12 unique keys
[V_1, V_2, ..., V_12] ← 12 unique values
  ↓
[12 attention heads]
├─ head_1: softmax(Q_1 K_1^T) V_1
├─ head_2: softmax(Q_2 K_2^T) V_2
├─ ...
└─ head_12: softmax(Q_12 K_12^T) V_12
  ↓
Concat + Project


GROUPED-QUERY ATTENTION:

Input
  ↓
[Q_1, Q_2, ..., Q_12] ← 12 unique queries
[K_1, K_2] ← 2 shared keys
[V_1, V_2] ← 2 shared values
  ↓
[12 attention heads, 2 groups]
Group 1:
├─ head_1: softmax(Q_1 K_1^T) V_1
├─ head_2: softmax(Q_2 K_1^T) V_1  ← same K_1, V_1
├─ head_3: softmax(Q_3 K_1^T) V_1
└─ head_6: softmax(Q_6 K_1^T) V_1

Group 2:
├─ head_7: softmax(Q_7 K_2^T) V_2
├─ head_8: softmax(Q_8 K_2^T) V_2  ← same K_2, V_2
└─ head_12: softmax(Q_12 K_2^T) V_2
  ↓
Concat + Project
```

#### 5. PRACTICAL EXAMPLE

**LLaMA-2 with GQA:**

Standard attention (like GPT-3):
```
80 query heads, 80 kv heads
KV cache at 4K context: large
Inference: slow
```

LLaMA-2 70B with GQA:
```
80 query heads, 8 kv heads (10x reduction!)
KV cache at 4K context: 10x smaller
Inference: much faster
Quality: very similar (empirically validated)
```

**Benchmark:**

```
Model | KV heads | KV cache size | Latency | Quality
MHA   | 80      | 100 MB/layer  | 1.0x    | 100%
GQA   | 8       | 10 MB/layer   | 0.8x    | 99%

Tradeoff: tiny quality loss, 10x smaller cache, faster inference
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand why GQA works?
- Can you discuss trade-offs?
- Do you know when to use GQA?

**Common mistakes:**
- Thinking GQA is approximation (sharing K,V still results in exact attention)
- Not understanding KV cache benefit (main advantage)
- Confusing with other compression techniques
- Saying GQA doesn't work (it does, adopted by LLaMA-2)

**How to stand out:**
- Explain that queries are unique, KV can be shared (attention mechanism allows it)
- Discuss that this matches human-like focus: many questions, few main points
- Mention that this is best for long-context inference
- Reference that LLaMA-2 70B with GQA beats LLaMA-1 with MHA
- Note that GQA is particularly important for MoE models

#### 7. FOLLOW-UP QUESTIONS

1. "Why can queries be unique but keys/values shared? Is there an information-theoretic justification?"

2. "GQA reduces KV cache size. Are there other benefits? Or is that the main one?"

3. "Could you have 1 kv head for entire model? What happens?"

---

### Question 30: How does Rotary Position Embedding (RoPE) work, and why is it preferred over learned positional embeddings?

#### 1. INTUITIVE EXPLANATION

Both add position information to embeddings, but differently:

**Learned PE:** Create a lookup table for positions 0-4096
- "Position 5" → [0.1, 0.2, ..., 0.5] (learned vector)
- Problem: Can't handle positions beyond 4096 at test time

**Rotary PE (RoPE):** Rotate query and key by position angle
- Position 5 → rotate by 5 × θ (some angle)
- Position 100 → rotate by 100 × θ
- Works for any position! (interpolation)

**Why RoPE is better:**
- ✅ Works for any sequence length
- ✅ Naturally encodes relative positions
- ✅ Theoretical elegance
- ❌ Slightly more complex to implement

#### 2. FORMAL TECHNICAL EXPLANATION

**Rotary Position Embedding:**

Apply rotation to query and key vectors in complex space:

```
Q_rotated(m) = R(m, θ) Q
K_rotated(m) = R(m, θ) K

Where:
m = position (0, 1, 2, ...)
θ = base angle (typically 10000)
R(m, θ) = rotation matrix by angle m × θ

For 2D space:
R(m, θ) = [cos(m×θ), -sin(m×θ)]
          [sin(m×θ),  cos(m×θ)]

For complex numbers:
z_rotated = z × e^{i×m×θ}
```

**Different rotation frequency per dimension:**

```
For each dimension d:
  θ_d = θ^{2d/D}  where D = hidden_dim
  
Dimension 0: θ_0 = θ^0 = 1 (fast rotation)
Dimension 1: θ_1 = θ^(2/D) (slightly slower)
...
Dimension D/2: θ_D/2 = θ^1 (slow rotation)

Lower dimensions rotate fast (capture short-range)
Higher dimensions rotate slow (capture long-range)
```

**Relative position property:**

```
Key insight: Q_rotated(m) · K_rotated(n) only depends on (m - n)!

dot(e^{i×m×θ}×Q, e^{i×n×θ}×K) = dot(Q, e^{i×(n-m)×θ}×K)

Proof:
  dot(e^{i×m×θ}×Q, e^{i×n×θ}×K)
  = dot(Q, e^{-i×m×θ} × e^{i×n×θ} × K)
  = dot(Q, e^{i×(n-m)×θ} × K)
  
So attention only sees relative distance, not absolute positions!
```

**Why this is powerful:**

```
Attention is relative position aware by design
If training on 4K tokens, model learns relative patterns
These patterns work for 8K tokens (position difference is what matters)
Automatic length extrapolation!
```

#### 3. STEP-BY-STEP WORKING

**Example: RoPE for 2D embeddings**

```
Dimension: 2
Base θ: 10000

θ_0 = 10000^0 = 1
θ_1 = 10000^(2/2) = 10000

Position 0:
  Rotation angle: 0
  R = Identity
  [x_0, x_1] → [x_0, x_1] (no rotation)

Position 1:
  Rotation angle: 1 radian
  R = [cos(1),  -sin(1)]  = [0.540, -0.841]
      [sin(1),   cos(1)]    [0.841,  0.540]
  [x_0, x_1] → [0.540×x_0 - 0.841×x_1, 0.841×x_0 + 0.540×x_1]

Position 2:
  Rotation angle: 2 radians
  R = [cos(2),  -sin(2)]  = [-0.416, -0.909]
      [sin(2),   cos(2)]    [0.909,  -0.416]
  [x_0, x_1] → [-0.416×x_0 - 0.909×x_1, 0.909×x_0 - 0.416×x_1]

Position 5:
  Rotation angle: 5 × 10000 = 50000 radians
  (very large rotation)
  Periodic: sin/cos repeat every 2π
  Effective angle: 50000 mod 2π ≈ complex calculation
  But mechanism works for any position!
```

**Relative position example:**

```
Q at position 0, K at position 3:
  Q_rot(0) = R(0, θ) Q
  K_rot(3) = R(3, θ) K
  
  Attention = Q_rot(0) · K_rot(3)^T
            = (R(0) Q) · (R(3) K)^T
            = Q · (R(0)^T R(3) K)^T
            = Q · (R(3-0) K)^T
            = Q · (R(3) K)^T  ← depends only on relative distance 3
            
Q at position 2, K at position 5:
  Relative distance: 5 - 2 = 3
  Attention = Q · (R(3) K)^T  ← SAME as above!
  
So positions (0,3) and (2,5) have same attention (same relative distance)
Model learns relative patterns, works for any absolute position!
```

#### 4. DIAGRAM

```
LEARNED POSITIONAL EMBEDDING:

Position Embedding Table:
  0 → [0.1, 0.2, ..., 0.5]
  1 → [0.15, 0.25, ..., 0.55]
  2 → [0.12, 0.22, ..., 0.52]
  ...
  4095 → [0.95, ...]
  4096 → ??? (out of bounds!)

Problem: Fixed table only works up to 4096


ROTARY POSITION EMBEDDING:

Position 0:
  Rotate by 0°
  Vector: [x, y] → [x, y]

Position 1:
  Rotate by 1 × θ
  Vector: [x, y] → [x×cos(θ) - y×sin(θ), x×sin(θ) + y×cos(θ)]

Position 2:
  Rotate by 2 × θ
  Vector: [x, y] → [x×cos(2θ) - y×sin(2θ), x×sin(2θ) + y×cos(2θ)]

Position 4096:
  Rotate by 4096 × θ
  Works fine!

Position 8192:
  Rotate by 8192 × θ
  Still works! (automatic length extension)
```

#### 5. PRACTICAL EXAMPLE

**Training vs Inference with RoPE:**

Training on 4K context:
```
Model learns: Position differences that matter
  - Distance 1: how close tokens relate
  - Distance 100: longer dependencies
  - Distance 1000: very long range
  
Model learns attention patterns for distances [0, 4000]
```

Inference on 8K context:
```
Test time: positions can be [0, 8000]
New distances: [0, 8000]

With learned PE: new distances never seen → fail
With RoPE: works fine!
  - RoPE extrapolates naturally through rotation
  - Model saw distance up to 4000 in training
  - RoPE handles 8000 by same mechanism

Result: Length generalization works!
```

**Real example: LLaMA with RoPE**

```
Trained on 4K context
Evaluated on 8K: Performance drops slightly (interpolation)
Evaluated on 32K: Performance drops more (extrapolation)

But doesn't completely fail (unlike learned PE which would break)

With position interpolation tricks:
  Can extend to 128K context
  Original model trained on 4K!
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand relative position property?
- Can you explain length generalization?
- Why rotation specifically?

**Common mistakes:**
- Thinking RoPE is "just rotation" (it's mathematically elegant)
- Not understanding relative position dependence
- Confusing with other position embeddings
- Saying RoPE requires no special implementation (it does)

**How to stand out:**
- Explain relative position property mathematically
- Discuss that attention is naturally relative-position-aware
- Mention that RoPE enables length extrapolation
- Reference that newer models (LLaMA, Mistral, etc.) use RoPE
- Note that position interpolation techniques extend context further

#### 7. FOLLOW-UP QUESTIONS

1. "RoPE relies on relative position property. Why doesn't learned PE have this property?"

2. "For very long extrapolation (4K trained, 100K test), does RoPE work or do you need other techniques?"

3. "Can you combine RoPE with KV cache? How does position encoding work in cached values?"
