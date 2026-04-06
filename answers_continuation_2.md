---

### Question 11: Explain the Query(Q), Key(K), and Value(V) in attention.

#### 1. INTUITIVE EXPLANATION

Think of attention like search in a document:
- **Query (Q)**: What am I looking for? ("Find relevant information")
- **Key (K)**: What is each position about? (Metadata tags on each document)
- **Value (V)**: The actual content to return (The document text itself)

When you ask "what does the author say about politics?":
- Your question is the Query
- Each paragraph's topic tags are Keys
- Each paragraph's text is Value
- Attention matches your query to relevant keys, then returns values

For "I ate an apple in the park", word "apple" uses attention to find:
- Q: "what precedes apple?" 
- K: "ate" has key "past verb", "in" has key "preposition"
- V: representation of "ate", representation of "in"
- Attention combines relevant values

#### 2. FORMAL TECHNICAL EXPLANATION

**Attention Mechanism:**

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

**Q, K, V are computed as:**
```
Q = input × W_q  (shape: [seq_len, d_k])
K = input × W_k  (shape: [seq_len, d_k])  
V = input × W_v  (shape: [seq_len, d_v])
```

Where W_q, W_k, W_v are learned projection matrices.

**Step-by-step:**

1. **Compute attention scores**: QK^T
   - Each query matched against all keys
   - Scores[i,j] = how much query i matches key j
   - Shape: [seq_len, seq_len]

2. **Scale by √d_k**: Divide by √d_k
   - d_k = 64 for 12-head attention (768/12 = 64)
   - Prevents scores from becoming too large
   - Stabilizes gradients

3. **Softmax**: softmax(scores)
   - Converts scores to probabilities
   - Sum across positions = 1
   - Shape: [seq_len, seq_len] (attention weights matrix)

4. **Weighted sum**: weights × V
   - Each value weighted by its attention weight
- Result: [seq_len, d_v]

**Why three separate projections?**
- Q represents "what are we looking for"
- K represents "what does this position offer"
- V represents "what information to return"
- Mathematically, this allows matching between Q and K spaces independent of V space

**Difference from dot product similarity:**
- Simple dot product: input·input^T (just self-similarity)
- Attention: (input×W_q)·(input×W_k)^T (learned matching spaces)
- The Ws allow different aspects to be matched

#### 3. STEP-BY-STEP WORKING

**Example: Attention for word "sat" in "The cat sat on the mat"**

Input: embedding vectors (768-dim each)
```
Token: The    cat    sat    on    the    mat
Index: 0      1      2      3      4      5
```

For head 1 (using 64-dim Q,K,V projections):

```
Step 1: Project to Q, K, V
Q_2 = embedding[2] × W_q = 64-dim vector for "sat"
K = [K_0, K_1, K_2, K_3, K_4, K_5] = 6 vectors of 64-dim each
V = [V_0, V_1, V_2, V_3, V_4, V_5] = 6 vectors of 64-dim each

Step 2: Compute scores
scores_2 = Q_2 · K^T = [Q_2·K_0, Q_2·K_1, ..., Q_2·K_5]
         = [0.5, 1.2, 2.3, 0.8, 1.5, 3.1]

Step 3: Scale by √d_k
scaled = scores / √64 = scores / 8
       = [0.0625, 0.15, 0.2875, 0.1, 0.1875, 0.3875]

Step 4: Softmax
weights = softmax(scaled)
        = [0.08, 0.10, 0.22, 0.11, 0.13, 0.36]
(Note: weights sum to 1.0, "mat" gets highest attention)

Step 5: Apply to values
output_2 = 0.08×V_0 + 0.10×V_1 + 0.22×V_2 + 0.11×V_3 + 0.13×V_4 + 0.36×V_5
        = weighted combination of all value vectors
        ≈ mostly from "mat" (36%), some from "sat" (22%), small amounts from others
```

Result: "sat" representation updated with mostly "mat" information, some "on", some self

#### 4. DIAGRAM

```
Input Sequence: [The, cat, sat, on, the, mat]
    ↓
Compute Q, K, V projections (for one head, 64-dim)
    ↓
For position "sat" (index 2):
    Q_2
    ↓
    ├─ Compute scores: Q_2 · K^T = [0.5, 1.2, 2.3, 0.8, 1.5, 3.1]
    ↓
    ├─ Scale: divide by √d_k = 8
    ↓
    ├─ Softmax: [0.08, 0.10, 0.22, 0.11, 0.13, 0.36]
    ↓
    ├─ Apply weights to V
    │  weighted_sum = 0.08×V_0 + 0.10×V_1 + 0.22×V_2 + 0.11×V_3 + 0.13×V_4 + 0.36×V_5
    ↓
    └─ output_2 = [updated representation for "sat"]

Repeat for 11 other attention heads in parallel
```

#### 5. PRACTICAL EXAMPLE

**BERT attention for "Apple released the iPhone":**

For word "released" (position 1):

Q (Query): "What events/actions happen around this word?"
K (Key): 
- "Apple" (company)
- "released" (past action)
- "the" (article)
- "iPhone" (product)
Values: representations

Attention learns to match:
- "released" query matches high with "iPhone" key (product of action)
- "released" query matches with "Apple" key (subject of action)
- Low match with "the" (just article)

Result: "released" representation becomes blend of "Apple" and "iPhone" info

Why this matters: "released" now understands it's about Apple releasing a product

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Can you explain Q, K, V from first principles?
- Why separate projections vs. just self-similarity?
- How does attention modify representations?

**Common mistakes:**
- Thinking Q, K, V are the same (they're different linear projections)
- Not understanding why we scale by √d_k
- Confusing attention scores with final representation
- Thinking attention only selects one value (it's a weighted blend)

**How to stand out:**
- Explain the mathematical intuition: Q·K^T is bilinear form in transformed spaces
- Discuss why separate V space matters (Q and K only need to match, V is content)
- Mention that learned W matrices enable task-specific attention
- Reference that different heads learn different matching functions
- Note that attention can be visualized (attention weights matrix) unlike other layers

#### 7. FOLLOW-UP QUESTIONS

1. "Why scale by √d_k specifically? What happens if you scale by d_k or don't scale at all?"

2. "Could you combine Q and K into one 'matching vector' instead of separate projections? Why or why not?"

3. "In self-attention, Q, K, V all come from the same input. What if you used different inputs for K and V but Q from the same?"

---

### Question 12: What is self-attention, and how does it work in Transformers?

#### 1. INTUITIVE EXPLANATION

Self-attention is when a sequence attends to itself. In "The cat sat on the mat":
- Each word looks at every other word (and itself)
- "cat" asks: "which words are relevant to me?" → sees "the" (article), "sat" (verb)
- "sat" asks: "which words are relevant to me?" → sees "cat" (subject), "on" (preposition)
- Etc.

It's like each word is asking "what context helps me understand my meaning?"

The clever part: all positions can process in parallel (unlike RNNs which go left-to-right). This makes it fast and enables capturing long-range dependencies.

#### 2. FORMAL TECHNICAL EXPLANATION

**Self-Attention Definition:**

Standard attention where Query, Key, Value all come from the same input:

```
SelfAttention(X) = softmax(XX^T W_q (W_k)^T / √d_k) X W_v
```

More precisely, in multi-head form:

```
For each head h:
  Q_h = X W_q^h
  K_h = X W_k^h
  V_h = X W_v^h
  head_h = softmax(Q_h K_h^T / √d_k) V_h

MultiHeadSelfAttention = Concat(head_1, ..., head_h) W_o
```

**Key Properties:**

1. **Permutation equivariance (before masking)**
   - Order-invariant: rearrange input tokens → rearrange outputs similarly
   - This is why positional encoding is necessary!

2. **Full context dependency**
   - Each position can attend to all other positions
   - Enables long-range dependencies (unlike RNNs with gradient vanishing)
   - Quadratic memory complexity O(n²)

3. **Parallelizable**
   - All positions computed simultaneously
   - Not sequential like RNNs
   - Training: 100x faster than equivalent RNN

4. **Sparse variants**
   - Flash Attention: optimized memory layout
   - Local attention: only attend to nearby tokens
   - Strided attention: skip every k tokens
   - Reduce O(n²) to O(n log n) or O(n k) for sparse variations

#### 3. STEP-BY-STEP WORKING

**Self-attention on "The cat sat":**

```
Input: X = [x_0="The", x_1="cat", x_2="sat"] (shape: [3, 768])

Step 1: Project to Q, K, V (for one head, 64-dim)
Q = X W_q = [q_0, q_1, q_2]
K = X W_k = [k_0, k_1, k_2]
V = X W_v = [v_0, v_1, v_2]

Step 2: Compute attention scores
Scores = Q K^T / √d_k
       = [[q_0·k_0, q_0·k_1, q_0·k_2],
          [q_1·k_0, q_1·k_1, q_1·k_2],
          [q_2·k_0, q_2·k_1, q_2·k_2]] / 8

Example values:
       = [[2.5, 1.5, 0.8],    (for "The": matches itself most)
          [1.2, 3.1, 2.4],    (for "cat": matches itself most)
          [0.6, 2.2, 2.9]]    (for "sat": matches itself most)

Step 3: Apply softmax to get attention weights
Weights_0 = softmax([2.5, 1.5, 0.8]) = [0.60, 0.25, 0.15]  (The attends to itself 60%)
Weights_1 = softmax([1.2, 3.1, 2.4]) = [0.10, 0.65, 0.25]  (cat attends to itself 65%)
Weights_2 = softmax([0.6, 2.2, 2.9]) = [0.08, 0.28, 0.64]  (sat attends to itself 64%)

Step 4: Apply weights to values
Output_0 = 0.60×v_0 + 0.25×v_1 + 0.15×v_2
Output_1 = 0.10×v_0 + 0.65×v_1 + 0.25×v_2
Output_2 = 0.08×v_0 + 0.28×v_1 + 0.64×v_2

Step 5: Concatenate and project (for multi-head)
Concat 12 heads: [output_0_h1, ..., output_0_h12, ...] → [head1_cat_h1, ...] (768-dim)
Project: concatenated × W_o → final output (768-dim)

Result: [updated_0, updated_1, updated_2]
```

#### 4. DIAGRAM

```
Input: "The cat sat" (3 tokens, 768-dim embeddings)
    ↓
[Self-Attention Mechanism]
    ├─ Project to Q, K, V (768 → 64×12 heads)
    │
    ├─ For each head (12 parallel):
    │   ├─ Compute Q K^T (attention scores)
    │   ├─ Scale by √d_k
    │   ├─ Softmax (get weights)
    │   └─ Apply to V (weighted sum)
    │
    ├─ Concatenate 12 heads (64×12 → 768)
    │
    └─ Project: W_o (768 → 768)
    ↓
Output: Updated representations
```

#### 5. PRACTICAL EXAMPLE

**Real self-attention in BERT for "good movie but sad ending":**

For word "movie":
- Queries all: "what relates to me?"
- Finds: "good" (adjective), "but" (contrast), "sad" (feeling about ending)
- Updates representation to encode: positive quality, followed by contrast

For word "ending":
- Queries all: "what relates to me?"
- Finds: "sad" (emotion), "but" (that precedes it), "movie" (what's ending)
- Updates representation to encode: sad conclusion of movie

Each position learns contextual meaning through parallel self-attention.

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- How does self-attention differ from vanilla attention?
- Why is parallelization important?
- Can you discuss limitations?

**Common mistakes:**
- Saying self-attention is "just Q, K, V from same input" without understanding implications
- Not mentioning the O(n²) complexity bottleneck
- Forgetting positional encoding necessity (self-attention is permutation-invariant)
- Thinking all attention is bidirectional (causal variant exists)

**How to stand out:**
- Explain permutation equivariance and why PE matters
- Discuss sparse attention variants and their trade-offs
- Mention that self-attention learns to focus on relevant context automatically
- Reference that interpretability comes from attention weights (unlike hidden layers)
- Note that Flash Attention is a major recent optimization

#### 7. FOLLOW-UP QUESTIONS

1. "Self-attention is O(n²) complexity. For n=100K tokens, that's 10B operations. How would you handle long sequences?"

2. "Self-attention is permutation-invariant. Why does positional encoding fix this instead of using sequential processing like RNNs?"

3. "What's the difference between self-attention and co-attention (attention between two different sequences)?"

---

### Question 13: Why do we scale the dot product attention by √dₖ in the Transformer architecture?

#### 1. INTUITIVE EXPLANATION

Without scaling, attention scores can get very large. With large scores, the softmax function becomes very peaked (almost all probability on one token), and gradients become tiny.

Scaling by √d_k keeps scores in a reasonable range where softmax produces a smoother distribution. This means gradients are healthier and learning works better.

It's like tuning the "sharpness" of attention focus—too sharp and you can't train well, too soft and you lose focus.

#### 2. FORMAL TECHNICAL EXPLANATION

**Why scaling is necessary:**

Dot product Q_i · K_i^T:
- If Q and K are random vectors in d-dimensional space
- Expected value of dot product: 0
- Variance of dot product: d (grows with dimension!)

For d_k = 64:
- Dot products typically in range [-8, 8] (rough std ≈ 8)
- After softmax: attention weights could be [0.05, 0.01, 0.94] (too sharp)
- Gradient ∂L/∂scores very small for non-maximum positions

**Scaling by √d_k:**

```
Scaled scores = Q K^T / √d_k
```

For d_k = 64:
- Divide by √64 = 8
- Scaled scores now in range [-1, 1] (typical)
- Softmax produces smoother distribution
- Gradients flow better

**Mathematical justification:**

If Q and K have variance σ_Q² and σ_K²:
- Dot product has variance: d_k × σ_Q² × σ_K²
- To keep variance = 1: divide by √(d_k × σ_Q² × σ_K²)
- Assuming σ_Q² = σ_K² = 1: divide by √d_k

**Softmax behavior:**

```
softmax(x) = exp(x) / sum(exp(x))
d(softmax)/dx = softmax(x) × (1 - softmax(x))
```

Large scores: softmax → [0, 0, ..., 1, 0, ...], gradient ≈ 0
Medium scores: softmax → [0.2, 0.3, 0.5], gradient non-zero

#### 3. STEP-BY-STEP WORKING

**Example: Attention with d_k = 64**

```
Unscaled case:
Q = [random vector, 64-dim], K = [random vector, 64-dim]
Q·K^T = 4.5 (typical value with variance ~64)

Scores = [4.5, -3.2, 2.1, -5.1, ...]
softmax([4.5, -3.2, 2.1, -5.1, ...]) = [0.95, 0.001, 0.04, 0.0001, ...]
                                         (very peaked!)

Gradients for [0.95, 0.001, 0.04, 0.0001]:
∂L/∂score_0 = 0.95 × (1 - 0.95) = 0.0475
∂L/∂score_1 = 0.001 × (1 - 0.001) ≈ 0.001 (tiny!)
(Hard to train: only position 0 gets meaningful gradient)

---

Scaled case (divide by √64 = 8):
Scaled scores = [4.5/8, -3.2/8, 2.1/8, -5.1/8, ...]
              = [0.56, -0.40, 0.26, -0.64, ...]

softmax([0.56, -0.40, 0.26, -0.64, ...]) = [0.35, 0.12, 0.28, 0.10, ...]
                                            (more balanced)

Gradients for [0.35, 0.12, 0.28, 0.10]:
∂L/∂score_0 = 0.35 × (1 - 0.35) = 0.228
∂L/∂score_1 = 0.12 × (1 - 0.12) = 0.106 (meaningful!)
∂L/∂score_2 = 0.28 × (1 - 0.28) = 0.202
∂L/∂score_3 = 0.10 × (1 - 0.10) = 0.090
(All positions get reasonable gradients for learning)
```

#### 4. DIAGRAM

```
Gradient Flow Comparison:

WITHOUT scaling (√d_k):
Dot products: values get large
    ↓
softmax → [0.99, 0.005, 0.004]
    ↓
Gradient ∂L/∂scores → [0.01, 0.005, 0.004]
    ↓
Learning very slow (tiny gradients)

WITH scaling (√d_k):
Dot products: values normalized
    ↓
softmax → [0.40, 0.35, 0.25]
    ↓
Gradient ∂L/∂scores → [0.24, 0.228, 0.1875]
    ↓
Learning smooth (healthy gradients)
```

#### 5. PRACTICAL EXAMPLE

**GPT-4 training with attention scaling:**

d_k = 128 (hidden_dim 12800 / 100 heads)

Without scaling:
- Q·K^T typical magnitude: ~√128 = 11.3
- Softmax very peaky
- Gradients vanish
- Training diverges or progresses very slowly

With scaling (divide by √128):
- Q·K^T / √128 typical magnitude: ~1
- Softmax balanced
- Gradients healthy
- Training stable and fast

**If you remove scaling:**
- Model still trains but much slower
- Convergence requires much higher learning rates
- Risk of training instability

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand why scaling is needed?
- Can you explain the gradient flow perspective?
- What happens without it?

**Common mistakes:**
- Saying "it's just a hyperparameter" (it's mathematically justified)
- Not understanding the gradient vanishing connection
- Thinking √d_k is arbitrary (it's optimal for variance preservation)
- Confusing this with other normalizations

**How to stand out:**
- Explain in terms of variance preservation
- Discuss softmax gradient properties
- Mention that other dimensions (d_v, d_ff) don't need scaling
- Reference that scaling keeps attention distribution entropy higher
- Note that this enables training stability without other tricks

#### 7. FOLLOW-UP QUESTIONS

1. "Why scale by √d_k but not d_k? Derive why √d_k is optimal."

2. "In multi-head attention, does each head need different scaling? Or is √d_k universal?"

3. "If you use values V with different dimension d_v ≠ d_k, do you scale by √d_k or √d_v?"

---

### Question 14: What is causal masking?

#### 1. INTUITIVE EXPLANATION

Causal masking prevents the model from "cheating" during training. In language modeling, you want to predict "The cat sat" given "The cat" — not peek at "sat" to help predict it.

It's like covering up the answers in a test while you're thinking through it. You can only look at information that came before.

Without causal masking during training: Model sees entire sentence and just memorizes next token (useless at inference when future is unknown)
With causal masking: Model learns to actually predict from context (works at inference too)

#### 2. FORMAL TECHNICAL EXPLANATION

**Causal Mask Definition:**

A mask matrix M where:
```
M[i,j] = 0 if j <= i (can attend to this position)
M[i,j] = -∞ if j > i (cannot attend to this position)
```

Applied to attention before softmax:

```
Scores = Q K^T (attention scores before masking)
Masked_Scores = Scores + Mask
Weights = softmax(Masked_Scores)
```

When softmax sees -∞: exp(-∞) = 0, so attention weight = 0

**Effect:**
- Position 0 ("The"): can attend to position 0 only
- Position 1 ("cat"): can attend to positions 0, 1
- Position 2 ("sat"): can attend to positions 0, 1, 2
- Position i: can attend to positions 0...i (and NOT future positions i+1...n)

**Why called "causal":**
- Causality: future cannot affect past
- Position i cannot depend on position j > i
- Maintains temporal causality

**Implementation:**

```python
def apply_causal_mask(scores, seq_len):
    mask = torch.triu(torch.ones(seq_len, seq_len) * -1e9, diagonal=1)
    return scores + mask
```

Upper triangular matrix with -inf above diagonal = causal mask

#### 3. STEP-BY-STEP WORKING

**Example: Causal masking for "The cat sat"**

```
Input: ["The", "cat", "sat"]
Indices: [0, 1, 2]

Step 1: Compute attention scores (before masking)
Scores = Q K^T = [[2.5, 1.5, 0.8],    (position 0 scores)
                    [1.2, 3.1, 2.4],    (position 1 scores)
                    [0.6, 2.2, 2.9]]    (position 2 scores)

Step 2: Create causal mask
Mask = [[0, -∞, -∞],
        [0,  0, -∞],
        [0,  0,  0]]

Step 3: Apply mask to scores
Masked = Scores + Mask
       = [[2.5, -∞, -∞],
          [1.2, 3.1, -∞],
          [0.6, 2.2, 2.9]]

Step 4: Apply softmax
Row 0: softmax([2.5, -∞, -∞]) = [1.0, 0, 0]  (can only attend to self)
Row 1: softmax([1.2, 3.1, -∞]) = [0.27, 0.73, 0]  (can attend to 0,1, not 2)
Row 2: softmax([0.6, 2.2, 2.9]) = [0.08, 0.28, 0.64]  (can attend to all)

Result: Attention weights after causal masking
```

#### 4. DIAGRAM

```
Sequence: "The cat sat"
Positions: [0,    1,    2]

Attention scores (pre-mask):
         0    1    2
    0 [2.5  1.5  0.8]
    1 [1.2  3.1  2.4]
    2 [0.6  2.2  2.9]

Causal mask (add -∞ to future):
         0    1    2
    0 [ 0   -∞   -∞ ]
    1 [ 0    0   -∞ ]
    2 [ 0    0    0 ]

After applying mask:
         0    1    2
    0 [2.5  -∞   -∞ ]  (position 0: can only see itself)
    1 [1.2  3.1  -∞ ]  (position 1: can see 0,1)
    2 [0.6  2.2  2.9]  (position 2: can see 0,1,2)

After softmax:
         0     1     2
    0 [1.0   0     0  ]
    1 [0.27  0.73  0  ]
    2 [0.08  0.28  0.64]

Each position looks at only itself and previous tokens!
```

#### 5. PRACTICAL EXAMPLE

**GPT during training vs inference:**

Training with causal masking:
- Sentence: "I love cats. They are adorable."
- Position 0 "I": predicts next token from context "" (start only)
- Position 1 "love": predicts next from "I"
- Position 2 "cats": predicts next from "I love"
- Position 6 "adorable": predicts next from all previous (causal)
- Loss computed only from "true" predictions, not cheating

Inference (same causal property):
- User types: "I love"
- Model generates position 2: uses "I love" (what model saw in training)
- User types: "I love cats"
- Model generates position 3: uses "I love cats"
- Behavior matches training!

**Why necessary:**
- Without causal mask at training: Model would see entire sentence "I love cats. They are adorable." when predicting position 2 ("cats")
- At inference: Model can only see "I love" so far
- Distribution mismatch → poor generation

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand why causal masking is needed?
- How does it differ at training vs. inference?
- What breaks without it?

**Common mistakes:**
- Thinking causal masking reduces computation (it doesn't, still O(n²))
- Confusing causal masking with sequence truncation
- Not understanding the train/inference mismatch problem
- Thinking you need it for encoder-only models (you don't, bidirectional is fine)

**How to stand out:**
- Explain the train/inference distribution mismatch
- Discuss exposure bias problem (model trained to predict from masked input, at inference predicts from its own generation)
- Mention prefix decoding: don't mask during training for certain applications
- Reference teacher forcing vs. free running inference
- Note that causal masking is only for decoder/generation models (not BERT)

#### 7. FOLLOW-UP QUESTIONS

1. "Without causal masking, the model would see the entire sequence during training. Why doesn't it just memorize training data?"

2. "At inference, you generate token-by-token but during training you process the whole sequence. How does the model generalize?"

3. "Some models use teacher forcing (always show true previous tokens) vs. scheduled sampling (show mix of true/generated). How do these relate to causal masking?"

