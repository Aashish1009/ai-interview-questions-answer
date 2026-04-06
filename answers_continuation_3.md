---

### Question 15: What are multi-head attention mechanisms? Why use multiple attention heads?

#### 1. INTUITIVE EXPLANATION

Multi-head attention is like having multiple people read the same document, each looking for different things:
- Person 1: looking for financial implications
- Person 2: looking for technical details  
- Person 3: looking for regulatory issues
- Person 4: looking for time references

Each finds different relevant parts. Combining all perspectives gives a richer understanding than any single person.

In transformers, each "head" learns to focus on different aspects of relationships between words. This allows the model to simultaneously understand syntax, semantics, entity relationships, etc.

Single head: limited to one type of pattern
Multiple heads: capture diverse linguistic patterns in parallel

#### 2. FORMAL TECHNICAL EXPLANATION

**Multi-Head Attention:**

```
MultiHeadAttention(Q, K, V) = Concat(head_1, ..., head_h) W^O

Where each head_i:
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
       = softmax(Q W_i^Q (K W_i^K)^T / √(d_k)) V W_i^V
```

**Key parameters:**
- h = number of heads (typically 8-12)
- d_model = total hidden dimension (768 for BERT, 4096 for GPT-3)
- d_k = d_v = d_model / h (dimension per head)
- W_i^Q, W_i^K, W_i^V: projection matrices for head i

**Computational complexity:**
- Single 768-dim attention: O(n² × 768)
- Multi-head (12 heads, 64-dim each): O(n² × 12 × 64) = O(n² × 768) (same cost!)
- Benefit: multiple attention patterns at no additional cost

**Why multiple heads matter (theoretically):**

A single attention head can only learn one matching function: Q·K^T in one subspace.

Multiple heads allow:
```
Head 1: [Subject-verb matches]
Head 2: [Noun-adjective matches]
Head 3: [Pronouns → antecedents]
Head 4: [Short-range syntax]
Head 5: [Long-range semantics]
...
```

Each head specializes in different linguistic phenomena.

#### 3. STEP-BY-STEP WORKING

**Example: BERT with 12 attention heads on "The cat sat"**

```
Input: X = [x_0="The", x_1="cat", x_2="sat"] (768-dim each)

For each head i (i = 1 to 12):

Head_i computation:
  d_k = 768 / 12 = 64
  
  Q_i = X W_i^Q (shape: [3, 64])
  K_i = X W_i^K (shape: [3, 64])
  V_i = X W_i^V (shape: [3, 64])
  
  Scores_i = Q_i K_i^T / √64
  Weights_i = softmax(Scores_i)
  head_i = Weights_i V_i (shape: [3, 64])

End for (all 12 heads computed in parallel)

Concatenate:
  Concat_all = [head_1, head_2, ..., head_12] (shape: [3, 768])
  
Project to output:
  Output = Concat_all W^O (shape: [3, 768], W^O: 768×768)
```

Result: Updated representations with contributions from all 12 heads

#### 4. DIAGRAM

```
Input: X (shape: [seq_len, 768])
    ↓
[Compute Q, K, V for each of 12 heads in parallel]
    ├─ Head 1: Q_1, K_1, V_1 (64-dim each)
    ├─ Head 2: Q_2, K_2, V_2 (64-dim each)
    ├─ ...
    └─ Head 12: Q_12, K_12, V_12 (64-dim each)
    ↓
[Compute attention for each head in parallel]
    ├─ head_1 = softmax(Q_1 K_1^T / √64) V_1
    ├─ head_2 = softmax(Q_2 K_2^T / √64) V_2
    ├─ ...
    └─ head_12 = softmax(Q_12 K_12^T / √64) V_12
    ↓
[Concatenate all heads]
    Concat = [head_1, head_2, ..., head_12] (shape: [seq_len, 768])
    ↓
[Output projection]
    Output = Concat × W^O (shape: [seq_len, 768])
```

#### 5. PRACTICAL EXAMPLE

**BERT analyzing "The quick brown fox jumps over the lazy dog":**

Head specialization (learned):
- Head 1: Pronoun resolution ("The" → "fox")
- Head 2: Adjective-noun agreement ("quick brown" → "fox")
- Head 3: Verb-subject links ("jumps" → "fox")
- Head 4: Preposition-object ("over" → "dog")
- Head 5-8: Other syntactic patterns
- Head 9-12: Semantic patterns, long-range dependencies

Each head produces different attention weights for same input.

Final representation: weighted combination of all head outputs

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Why multiple heads vs. single large attention?
- Can you discuss head specialization?
- What happens with different numbers of heads?

**Common mistakes:**
- Thinking multi-head adds computational cost (it doesn't)
- Saying all heads learn the same thing
- Not understanding why we split d_model (enables parallelism)
- Thinking you can have any number of heads (divisibility matters)

**How to stand out:**
- Explain that h heads = h different subspaces for matching
- Discuss attention head specialization empirically observed in literature
- Mention pruning: some heads can be removed without hurting performance
- Reference work showing head-pruning: redundancy exists
- Note that multi-head allows diversity: different heads for different tasks

#### 7. FOLLOW-UP QUESTIONS

1. "If you have 12 heads, are they all necessary? Could you use 6 heads with 2x larger d_k?"

2. "Do attention heads specialize into consistent patterns? How would you measure head specialization?"

3. "What's the optimal number of heads? Is it always h = 12, or does it depend on task/model size?"

---

### Question 16: What is the context window in LLMs, and why does it matter?

#### 1. INTUITIVE EXPLANATION

The context window is how much text the model can "see" at once. It's like a reader who can only remember the last N words they read.

- GPT-2: 1024 tokens context
- GPT-3.5: 4096 tokens
- Claude 3: 200,000 tokens
- Gemini 1.5: 1,000,000 tokens

Why it matters:
- Small window: can't discuss whole documents (have to break them into chunks)
- Large window: can analyze books, multiple documents, long conversations
- Larger window = more computation (attention is O(n²))

It's like the difference between reading one paragraph at a time vs. reading an entire book.

#### 2. FORMAL TECHNICAL EXPLANATION

**Context Window Definition:**

The maximum sequence length n that the model can process:
```
n = context_window_size
Input tokens: [t_1, t_2, ..., t_n]
Attention: quadratic in n
```

**Computational impact:**

Attention complexity: O(n²d) where d = hidden dimension
```
For n = 4096, d = 4096:  4096² × 4096 = 68.7 billion operations
For n = 32K, d = 4096:   32K² × 4096 = 4.3 trillion operations (4.8x more!)
For n = 200K, d = 4096:  200K² × 4096 = 163 trillion operations (238x more!)
```

**Memory impact:**

KV cache for generation: O(n × d)
```
For batch_size=1, n=4096, d=4096:
  KV cache = 2 × 4096 × 4096 × 4 bytes = 128 MB

For batch_size=1, n=200K, d=4096:
  KV cache = 2 × 200K × 4096 × 4 bytes = 6.4 GB (50x more!)
```

**Length generalization:**

Model trained on n=4096 may not work well on longer sequences due to:
- Positional encodings trained up to 4096
- Attention patterns learned for shorter sequences
- Extrapolation beyond training distribution

**Solutions for longer contexts:**

1. **Longer training**: Train on longer sequences (expensive)
2. **Positional embedding interpolation**: Scale positional encodings
3. **Sliding window**: Process in chunks with overlap
4. **Sparse attention**: Attend to subset of positions
5. **Flash Attention**: Optimize memory layout (still O(n²) but practical)
6. **Linear attention**: Approximate with O(n) complexity

#### 3. STEP-BY-STEP WORKING

**Example: Processing long document with 8K context window**

```
Document length: 10,000 tokens
Context window: 8,192 tokens

Approach 1: Truncation (naive)
  Process: tokens [0:8192]
  Lose: tokens [8192:10000]
  Problem: Important information in last 1808 tokens ignored

Approach 2: Sliding window
  Window 1: tokens [0:8192]
  Window 2: tokens [2048:10240] (overlap: 2048)
  Window 3: tokens [4096:12288] (goes beyond doc, pad with special token)
  Process each separately, then merge results
  Problem: No context between windows

Approach 3: Hierarchical chunking
  Chunk 1: tokens [0:4096] → embed chunk_1
  Chunk 2: tokens [4096:8192] → embed chunk_2
  Chunk 3: tokens [8192:10000] → embed chunk_3
  Context: [chunk_1_summary, chunk_2_summary, chunk_3_summary] (fits in window)
  Process: embed chunks + context
  Benefit: Get cross-chunk context

Approach 4: RAG (Retrieval-Augmented Generation)
  Index document in vector database
  Query with user question
  Retrieve top-k relevant chunks
  Process: retrieved_chunks + query
  Benefit: Only process relevant parts
```

#### 4. DIAGRAM

```
Document Processing with Limited Context:

10K Token Document:
[======================================================]

Context Window: 8192 tokens

Option 1: Truncation
[First 8K]...(lose last 2K)

Option 2: Sliding Window
[Window 1: 8K overlap with next]
         [Window 2: 8K overlap with next]
                 [Window 3: remaining]

Option 3: Hierarchical
[Chunk1:4K] [Chunk2:4K] [Chunk3:2K]
      ↓           ↓           ↓
[Embed all 3 chunks → summaries]
      ↓
[Summary1, Summary2, Summary3] + Query (fits in 8K window)
      ↓
[Process with full context awareness]
```

#### 5. PRACTICAL EXAMPLE

**ChatGPT (4K context) vs. Claude (200K context) on analyzing book:**

ChatGPT with book:
- Book is 100K tokens
- Can only process 4K at a time
- Would need 25 separate API calls
- No way to get book-wide themes
- Cost: 25 × $0.03 = $0.75
- Time: requires manual chunking and coordination

Claude with 200K context:
- Entire book fits in context
- One API call
- Can identify cross-chapter themes
- More coherent analysis
- Cost: 1 × $0.25 = $0.25 (cheaper!)
- Time: single call, faster

**Why context window matters for RAG:**
- Small window: must retrieve few chunks (misses context)
- Large window: retrieve more chunks (better context, more computation)
- Trade-off: accuracy vs. latency/cost

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand O(n²) attention scaling?
- What are trade-offs?
- How do you handle longer documents?

**Common mistakes:**
- Thinking larger context is always better (increases cost/latency exponentially)
- Not understanding that models trained on 4K don't work on 32K
- Forgetting positional encoding generalization issues
- Saying "just use a longer context window" (ignores computation)

**How to stand out:**
- Explain O(n²) scaling and practical limits
- Discuss length extrapolation: positional encodings must generalize
- Mention recent work: RoPE enables context length extension
- Reference Flash Attention: optimization not breakthrough
- Note that 200K context is recent (2024), was 4K just years ago

#### 7. FOLLOW-UP QUESTIONS

1. "Attention is O(n²). At what context length does this become impractical on consumer hardware? What's the CPU/GPU memory bottleneck?"

2. "You train a model on 4K context, then want to use it on 32K. Positional encodings fail. How would you solve this?"

3. "Which is more important for QA task: larger context window or better retrieval? Why?"

---

### Question 17: What is temperature in the context of LLMs, and how does it affect output?

#### 1. INTUITIVE EXPLANATION

Temperature controls how "creative" or "focused" the model is:

- **Low temperature (0.1)**: Model is confident, picks most likely tokens, output is repetitive/deterministic
- **Medium temperature (0.7-1.0)**: Balanced, reasonable randomness
- **High temperature (2.0)**: Model is wild, picks rare tokens, output is rambling/nonsensical

Think of it like adjusting risk tolerance:
- Careful writer (low T): uses safe, common words
- Normal writer (medium T): balanced creativity
- experimental writer (high T): uses obscure vocabulary, takes risks

#### 2. FORMAL TECHNICAL EXPLANATION

**Temperature in sampling:**

```
Original logits: [3.2, 1.5, 0.8, 2.1, ...]

Apply temperature:
scaled_logits = logits / temperature

Low temperature (T=0.1):
  scaled = [32, 15, 8, 21, ...]
  probabilities ≈ [0.99, 0.005, 0.003, 0.002, ...]
  (peaked, very confident)

Medium temperature (T=1.0):
  scaled = [3.2, 1.5, 0.8, 2.1, ...]
  probabilities ≈ [0.50, 0.15, 0.08, 0.27, ...]
  (balanced)

High temperature (T=2.0):
  scaled = [1.6, 0.75, 0.4, 1.05, ...]
  probabilities ≈ [0.35, 0.18, 0.14, 0.33, ...]
  (flattened, all options similar)
```

**Mathematical relationship:**

```
P_τ(token) = exp(logit / τ) / Σ exp(logit' / τ)

As τ → 0:   P → one-hot (argmax distribution)
As τ → ∞:   P → uniform (all tokens equally likely)
```

**Entropy relationship:**

```
Entropy = -Σ P(t) log P(t)

Low τ:   Low entropy (certain predictions)
High τ:  High entropy (uncertain predictions)
```

#### 3. STEP-BY-STEP WORKING

**Example: Sampling next word in "The quick brown fox..."**

Raw model logits:
```
Token: jumps  runs  hops  walks  sleeps  ...
Logit:  3.2   1.5   0.8   2.1   -1.5   ...
```

**Temperature = 0.1 (very low):**
```
Scaled logits = [32, 15, 8, 21, -15]
exp(logits) = [e^32, e^15, e^8, e^21, e^-15]
            = [very large, large, small, very large, tiny]
Softmax: "jumps" gets ~0.60, "walks" gets ~0.38, others ~0.02
→ Almost always picks "jumps" or "walks" (deterministic)
```

**Temperature = 1.0 (baseline):**
```
Scaled logits = [3.2, 1.5, 0.8, 2.1, -1.5]
exp(logits) = [e^3.2, e^1.5, e^0.8, e^2.1, e^-1.5]
            = [24.5, 4.5, 2.2, 8.2, 0.2]
Softmax: "jumps"(0.55), "walks"(0.19), "runs"(0.10), "hops"(0.05), "sleeps"(0.01)
→ Mostly jumps, sometimes variations
```

**Temperature = 2.0 (high):**
```
Scaled logits = [1.6, 0.75, 0.4, 1.05, -0.75]
exp(logits) = [e^1.6, e^0.75, e^0.4, e^1.05, e^-0.75]
            = [4.95, 2.1, 1.5, 2.9, 0.47]
Softmax: "jumps"(0.35), "walks"(0.21), "runs"(0.15), "hops"(0.21), "sleeps"(0.08)
→ Much more variation, decent chance of "hops" or "walks"
```

**Temperature → 0 (limit):**
```
Scaled logits = [∞, 0, 0, 0, 0]
Softmax: [1, 0, 0, 0, 0]
→ Always picks highest logit token (greedy decoding)
```

#### 4. DIAGRAM

```
Temperature Effect on Token Distribution:

Token: A(3.2) B(1.5) C(0.8) D(2.1) E(-1.5)

Temperature = 0.1
████████████████ A(0.99)
█ B(0.005)
█ C(0.003)
█ D(0.002)
█ E(0.0001)
[Very confident, peaked distribution]

Temperature = 1.0
████████ A(0.50)
██ B(0.15)
█ C(0.08)
███ D(0.27)
[Balanced distribution]

Temperature = 2.0
████ A(0.35)
███ B(0.18)
██ C(0.14)
███ D(0.33)
[Flattened, more uniform]

Temperature → ∞
██ A(0.20)
██ B(0.20)
██ C(0.20)
██ D(0.20)
██ E(0.20)
[Approaches uniform]
```

#### 5. PRACTICAL EXAMPLE

**ChatGPT with different temperatures:**

Prompt: "Complete this sentence: The capital of France is..."

Temperature = 0.0 (argmax):
Output: "Paris. Paris is the capital of France and..."
(Repetitive, only most likely tokens)

Temperature = 0.7 (default):
Output: "Paris. It's known for the Eiffel Tower and..."
(Natural, varied, still coherent)

Temperature = 1.5 (creative):
Output: "Paris. Sometimes spelled Parisienne. It's the City of Lights..."
(More creative, sometimes odd word choices)

Temperature = 2.5 (very creative):
Output: "Paris. Well, the Gallic-Prankish nomenclatural appellative for..."
(Often nonsensical, rare vocabulary)

**Practical use cases:**
- Chatbot (helpful, coherent): T=0.7-0.9
- Creative writing: T=1.0-1.3
- Code generation (must be correct): T=0.0-0.2
- Brainstorming (diverse ideas): T=1.5-2.0

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand temperature's effect on distribution?
- Can you explain trade-offs?
- When to use what temperature?

**Common mistakes:**
- Thinking temperature is "randomness" (it's softmax scaling)
- Not explaining that T=0 is deterministic (argmax)
- Confusing T=1.0 as "random" (it's baseline model distribution)
- Thinking very high T helps (usually produces garbage)

**How to stand out:**
- Explain entropy relationship
- Discuss top-k and top-p as complementary techniques
- Mention that T affects both probability but not the model itself
- Reference that T=0 is equivalent to greedy decoding
- Note that different tasks need different T values

#### 7. FOLLOW-UP QUESTIONS

1. "What's the difference between sampling with T=2.0 vs. sampling with T=1.0 and then filtering low-probability tokens? Are they equivalent?"

2. "If you set T=0, you get argmax decoding. But the model still computes logits. Is there a way to speed this up?"

3. "For a translation task, would you use high or low temperature? Explain the trade-offs."

---

### Question 18: Explain Top-p (nucleus) sampling and Top-k sampling. How do they differ?

#### 1. INTUITIVE EXPLANATION

Both Top-k and Top-p are ways to limit which tokens the model can pick:

**Top-k**: Only consider the k most likely tokens
- Top-3 on a distribution [0.4, 0.3, 0.2, 0.05, 0.05]: pick from {first, second, third} (ignore tail)
- Forces diversity by excluding rare tokens
- Problem: sometimes picks low-probability token (0.05) when only 3 exist

**Top-p (nucleus)**: Only consider tokens until cumulative probability reaches p
- On [0.4, 0.3, 0.2, 0.05, 0.05], if p=0.9: pick from {0.4, 0.3, 0.2} (covers 90%)
- Adapts to distribution shape: many modes → larger set, peaked → smaller set
- Usually produces better, more natural text

It's like: Top-k says "pick from top 3 items", Top-p says "pick from items covering top 80% of value"

#### 2. FORMAL TECHNICAL EXPLANATION

**Top-k Sampling:**

```
1. Compute probabilities: P(token)
2. Find top-k tokens by probability
3. Set all other tokens to P = 0
4. Renormalize remaining tokens to sum to 1
5. Sample from this filtered distribution
```

Example with k=3:
```
Original: [0.40, 0.30, 0.20, 0.05, 0.03, 0.02]
Top-3: [0.40, 0.30, 0.20, 0, 0, 0]
Renormalized: [0.40/(0.40+0.30+0.20), ...] = [0.4/0.9, 0.3/0.9, 0.2/0.9] = [0.44, 0.33, 0.22]
Sample from: [0.44, 0.33, 0.22]
```

**Top-p (Nucleus) Sampling:**

```
1. Compute probabilities: P(token)
2. Sort in descending order
3. Find smallest set of tokens whose cumulative probability ≥ p
4. Set all other tokens to P = 0
5. Renormalize remaining tokens to sum to 1
6. Sample from this filtered distribution
```

Example with p=0.9:
```
Original (sorted): [0.40, 0.30, 0.20, 0.05, 0.03, 0.02]
Cumulative: [0.40, 0.70, 0.90, 0.95, 0.98, 1.00]
Take tokens where cumulative ≤ 0.9: [0.40, 0.30, 0.20]
Renormalized: [0.44, 0.33, 0.22]
Sample from: [0.44, 0.33, 0.22]
```

**Comparison:**

| | Top-k | Top-p |
|---|---|---|
| **Fixed size** | Always k tokens | Varies by distribution |
| **High-confidence case** | Includes irrelevant low-prob | Stops early, saves computation |
| **Multiple modes** | Might truncate good options | Includes all relevant modes |
| **Distribution adaptive** | No | Yes |
| **Computational cost** | O(n log k) | O(n log n) (need to sort) |

#### 3. STEP-BY-STEP WORKING

**Example 1: Narrow distribution (high confidence)**

Logits: [5.0, 3.0, 1.0, 0.0, -1.0]
Probabilities: [0.72, 0.20, 0.05, 0.02, 0.01]

Top-k=3:
```
Top-3: [0.72, 0.20, 0.05]
Renormalized: [0.75, 0.21, 0.05]
Sample from 3 tokens
```

Top-p=0.9:
```
Cumulative: [0.72, 0.92, 0.97, 0.99, 1.00]
Stop at 0.92 (≥ 0.9): take [0.72, 0.20]
Renormalized: [0.78, 0.22]
Sample from 2 tokens (more efficient!)
```

**Result for narrow distribution: Top-p is better (fewer tokens, still captures mass)**

---

**Example 2: Broad distribution (uncertain)**

Logits: [2.0, 1.8, 1.6, 1.4, 1.2]
Probabilities: [0.28, 0.24, 0.21, 0.18, 0.09]

Top-k=3:
```
Top-3: [0.28, 0.24, 0.21]
Renormalized: [0.35, 0.30, 0.26]
Sample from 3 tokens (loses 4th option with 0.18)
```

Top-p=0.9:
```
Cumulative: [0.28, 0.52, 0.73, 0.91, 1.00]
Stop at 0.91 (≥ 0.9): take [0.28, 0.24, 0.21, 0.18]
Renormalized: [0.31, 0.26, 0.23, 0.20]
Sample from 4 tokens (keeps all good options)
```

**Result for broad distribution: Top-p includes more tokens (more diversity)**

#### 4. DIAGRAM

```
Probability Distribution:

High-confidence (narrow):
█████████████ 0.72
██ 0.20
█ 0.05
█ 0.02
█ 0.01

Top-k=3: [0.72, 0.20, 0.05] → covers 97% probability
Top-p=0.9: [0.72, 0.20] → covers 92% probability
Winner: Top-p more efficient

---

Multi-modal (broad):
████ 0.28
███ 0.24
███ 0.21
███ 0.18
██ 0.09

Top-k=3: [0.28, 0.24, 0.21] → covers 73%, excludes 0.18 mode
Top-p=0.9: [0.28, 0.24, 0.21, 0.18] → covers 91%, includes all modes
Winner: Top-p captures more diversity
```

#### 5. PRACTICAL EXAMPLE

**Text generation with Top-k vs Top-p:**

Prompt: "The weather today is..."

Top-k=5:
```
Tokens: [sunny(0.25), cloudy(0.20), rainy(0.15), snowy(0.13), windy(0.12), ...]
Takes all 5 → rich diversity
Problem: Top-5 might include lower-quality tail tokens
```

Top-p=0.9:
```
Cumulative: [0.25, 0.45, 0.60, 0.73, 0.85]
Stops at 0.85 (< 0.9) or includes next → depends on 6th token
If 6th is 0.08: cumulative=0.93, includes it
If next 3 sum to 0.05: stops at 5 tokens
Adaptive: includes quality tokens, excludes garbage
```

**Practical results:**

Top-k=5 output: "The weather today is very beautiful."
(Good, but occasionally picks weird word from lower-probability tokens)

Top-p=0.9 output: "The weather today is rainy."
(More natural, better quality)

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand difference between Top-k and Top-p?
- When to use each?
- Can you discuss distribution adaptiveness?

**Common mistakes:**
- Thinking Top-k and Top-p do the same thing
- Not understanding renormalization
- Saying Top-p is always better (depends on distribution)
- Confusing Top-p with temperature (they're different)

**How to stand out:**
- Explain that Top-p is adaptive to distribution shape
- Discuss the computational cost: Top-p requires sorting
- Mention that Top-p + temperature is common combination
- Reference typical values: Top-p=0.9, Top-k not often used alone
- Note that these are sampling filters, not model changes

#### 7. FOLLOW-UP QUESTIONS

1. "Top-k=k and Top-p=1.0 are both unconstrained. What about Top-k=∞ or Top-p=0?"

2. "How would you combine Top-k and Top-p? Apply both filters?"

3. "For code generation, should you use high or low Top-p? Explain the trade-off."

