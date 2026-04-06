---

### Question 23: What is KV cache, and how does it speed up inference?

#### 1. INTUITIVE EXPLANATION

When generating text token-by-token, you recompute the same thing over and over.

Generating "The cat sat on the mat":

Without KV cache:
- Token 1 "The": Process "The" → compute attention
- Token 2 "cat": Process "The cat" → compute attention (recompute "The"'s attention!)
- Token 3 "sat": Process "The cat sat" → compute attention (recompute "The" and "cat"!)
- Token 4 "on": Process "The cat sat on" → compute attention (recompute previous three!)

Each new token requires recomputing attention for ALL previous tokens. Wasteful!

With KV cache:
- Token 1 "The": Compute attention, save K and V for "The"
- Token 2 "cat": Compute only "cat"'s attention, reuse cached K,V from "The"
- Token 3 "sat": Compute only "sat"'s attention, reuse cached K,V from "The", "cat"

Same results, but 10-100x faster because we don't recompute.

#### 2. FORMAL TECHNICAL EXPLANATION

**Standard attention (without cache):**

For position i, compute:
```
Q_i = query at position i
K = all keys [K_0, K_1, ..., K_i]
V = all values [V_0, V_1, ..., V_i]

Attention_i = softmax(Q_i K^T / √d_k) V

Time: O(i × d_k) for position i
```

**With KV cache:**

Cache stores K and V for all previous positions:
```
cache = {
  K: [K_0, K_1, ..., K_{i-1}],  (stored from previous steps)
  V: [V_0, V_1, ..., V_{i-1}]
}

For new position i:
  Q_i = compute fresh
  K_i = compute fresh
  V_i = compute fresh
  
  K_full = [cache.K, K_i]  (concatenate)
  V_full = [cache.V, V_i]
  
  Attention_i = softmax(Q_i K_full^T / √d_k) V_full
  
  Update cache:
  cache.K.append(K_i)
  cache.V.append(V_i)
  
Time: O(d_k) for new position (constant, not O(i))
```

**Memory cost of KV cache:**

```
For each layer, each head:
  K shape: [seq_len, d_k]
  V shape: [seq_len, d_v]
  
For GPT-4:
  num_layers = 120
  num_heads = 100
  d_k = d_v = 128
  seq_len = 4096 (during generation)
  dtype = float16 (2 bytes)
  
KV cache = 2 × (layers × heads × seq_len × d_k × dtype)
         = 2 × (120 × 100 × 4096 × 128 × 2)
         = 2 × 124.9 GB
         ≈ 250 GB per position
         
For 1000 tokens generated: 250 TB (impossible!)
```

**Practical numbers (GPT-4 from OpenAI research):**

```
Without KV cache (recompute everything):
  Generate 100 tokens: 100 forward passes
  Time: ~4 seconds
  
With KV cache (compute only new token):
  Generate 100 tokens: 100 forward passes (1 new token each)
  Time: ~0.5 seconds
  
Speedup: 8x faster
```

**Implementation (PyTorch-style pseudocode):**

```python
def generate_with_cache(model, prompt_tokens, max_new_tokens):
    cache = None
    tokens = prompt_tokens.copy()
    
    for step in range(max_new_tokens):
        # Forward pass with cache
        logits, cache = model.forward(tokens[-1:], cache=cache)
        # Note: only passing last token, using cached KV for all previous
        
        # Sample next token
        next_token = sample(logits)
        tokens.append(next_token)
    
    return tokens

def generate_without_cache(model, prompt_tokens, max_new_tokens):
    tokens = prompt_tokens.copy()
    
    for step in range(max_new_tokens):
        # Forward pass without cache: recompute everything
        logits = model.forward(tokens)  # Full sequence each time!
        
        # Sample next token
        next_token = sample(logits)
        tokens.append(next_token)
    
    return tokens
```

#### 3. STEP-BY-STEP WORKING

**Example: Generating "cat sat mat" with cache**

```
Initial prompt: "The"
Tokens: [The]
Cache: empty

STEP 1: Generate 2nd token
Input: [The]
Compute:
  - Position 0 (The):
    Q_0 = embed["The"] → query
    K_0 = embed["The"] → key
    V_0 = embed["The"] → value
    Attention_0 = softmax(Q_0 K_0^T) V_0 = [something]
    
Save to cache:
  cache.K = [K_0]
  cache.V = [V_0]
  
Output: logits for next token
Sample: "cat"

STEP 2: Generate 3rd token
Input: [cat]  (only new token!)
Compute:
  - Position 1 (cat):
    Q_1 = embed["cat"] → query (fresh)
    K_1 = embed["cat"] → key (fresh)
    V_1 = embed["cat"] → value (fresh)
    
    K_all = [cache.K, K_1] = [K_0, K_1]
    V_all = [cache.V, V_1] = [V_0, V_1]
    
    Attention_1 = softmax(Q_1 [K_0, K_1]^T) [V_0, V_1]
                = weighted blend of V_0 (The) and V_1 (cat)
    
Save to cache:
  cache.K = [K_0, K_1]
  cache.V = [V_0, V_1]
  
Output: logits for next token
Sample: "sat"

STEP 3: Generate 4th token
Input: [sat]
Compute:
  - Position 2 (sat):
    Q_2 = embed["sat"]
    K_2 = embed["sat"]
    V_2 = embed["sat"]
    
    K_all = [cache.K, K_2] = [K_0, K_1, K_2]
    V_all = [cache.V, V_2] = [V_0, V_1, V_2]
    
    Attention_2 = softmax(Q_2 [K_0, K_1, K_2]^T) [V_0, V_1, V_2]
    
Save to cache:
  cache.K = [K_0, K_1, K_2]
  cache.V = [V_0, V_1, V_2]

Result: "The cat sat mat"

Time without cache:
  Step 1: 1 token forward pass
  Step 2: 2 token forward pass (recompute step 1 too!)
  Step 3: 3 token forward pass
  Total: 1 + 2 + 3 = 6 forward passes

Time with cache:
  Step 1: 1 token forward pass
  Step 2: 1 token forward pass (use cache)
  Step 3: 1 token forward pass (use cache)
  Total: 1 + 1 + 1 = 3 forward passes (2x speedup!)
  
For 1000 tokens: 1 + 1000 forward passes vs. (1+2+...+1000) = 500K forward passes
Speedup: 500x!
```

#### 4. DIAGRAM

```
WITHOUT KV CACHE:

Step 1:
Input: [The]
Compute: All attention (1 position)
Time: 1 unit

Step 2:
Input: [The, cat]
Compute: All attention (2 positions) ← recompute "The"!
Time: 2 units

Step 3:
Input: [The, cat, sat]
Compute: All attention (3 positions) ← recompute "The", "cat"!
Time: 3 units

Total: 1 + 2 + 3 = 6 units


WITH KV CACHE:

Step 1:
Input: [The]
Compute: Attention for [The]
Cache:
  K_cache = [K_The]
  V_cache = [V_The]
Time: 1 unit

Step 2:
Input: [cat]
Attention: concat([K_The], K_cat) ← reuse cache!
Cache:
  K_cache = [K_The, K_cat]
  V_cache = [V_The, V_cat]
Time: 1 unit

Step 3:
Input: [sat]
Attention: concat([K_The, K_cat], K_sat) ← reuse cache!
Cache:
  K_cache = [K_The, K_cat, K_sat]
  V_cache = [V_The, V_cat, V_sat]
Time: 1 unit

Total: 1 + 1 + 1 = 3 units
Speedup: 2x
```

#### 5. PRACTICAL EXAMPLE

**OpenAI's KV cache in production:**

GPT-4 generating a 1000-token response:

Without KV cache (wasteful):
- First token: 1000 forward passes (compute all 4096 context + generate)
- Second token: 1000 forward passes (recompute context!)
- ... x 1000 tokens
- Total: 1,000,000+ forward passes
- Time: 100+ seconds
- Cost: Expensive

With KV cache (smart):
- First token: 1000 forward passes (full context)
- Remaining 999 tokens: 1 forward pass each (cached context)
- Total: 1000 + 999 = 1999 forward passes
- Time: 2 seconds
- Cost: 500x cheaper, 50x faster

**Real world impact:**
- ChatGPT feels instant because of KV cache
- Without it: would be unusably slow
- This is why vLLM and TensorRT-LLM (optimized serving) are critical

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand why KV cache is needed?
- Can you explain the speedup math?
- Do you know memory implications?

**Common mistakes:**
- Thinking KV cache makes model "remember" (it doesn't)
- Not understanding the O(n²) → O(n) speedup
- Forgetting about memory costs (cache grows with sequence)
- Saying "cache reduces memory usage" (actually increases it!)

**How to stand out:**
- Explain quadratic attention becomes linear generation
- Discuss memory cost tradeoff (speed vs. memory)
- Mention Paged Attention: optimizes cache memory layout
- Reference that vLLM, TensorRT-LLM use cache optimization
- Note that cache is essential for long-context models

#### 7. FOLLOW-UP QUESTIONS

1. "KV cache grows with sequence length. For a 200K context window, how much memory is the cache? Is it practical?"

2. "During training, do we use KV cache? Why or why not?"

3. "If you have batch_size=100 concurrent requests, each generating 1000 tokens, how much KV cache memory is needed?"

---

### Question 24: Explain the difference between autoregressive and masked language modeling.

#### 1. INTUITIVE EXPLANATION

Two different ways to train language models:

**Autoregressive (GPT-style):**
- Learn to predict next token given previous tokens
- Training: "The cat sat" → predict "on"
- Like reading left-to-right, always predicting future
- Uses past context only

**Masked (BERT-style):**
- Learn to fill in blanks by looking at surrounding context
- Training: "The [MASK] sat on the mat" → predict "cat"
- Like a cloze test in English class
- Uses both left and right context

**Analogy:**
- Autoregressive: "I've read up to page 50. What happens next?"
- Masked: "Chapter 5 page 3 is torn. Based on pages 2 and 4, what's missing?"

**Key difference:**
- Autoregressive: One-way, causal
- Masked: Two-way, bidirectional

#### 2. FORMAL TECHNICAL EXPLANATION

**Autoregressive Language Modeling:**

```
Loss = -Σ log P(t_i | t_1, ..., t_{i-1})

For each position i, predict token given all previous tokens
During training:
  Input: [t_1, t_2, ..., t_{i-1}]
  Target: t_i
  Model: learn P(t_i | context)
  
Use causal masking: position i can't see position j > i
```

**Masked Language Modeling (MLM):**

```
Loss = -Σ log P(t_masked | all_tokens_except_masked)

For each masked position i:
  Mask token: t_i → [MASK]
  Input: [t_1, ..., [MASK], ..., t_n]  (full sequence visible)
  Target: t_i
  Model: learn P(t_i | full_context)
  
Don't mask all positions: randomly choose 15% to mask
- 80% of time: [MASK] token
- 10% of time: random token
- 10% of time: original token
(To prevent overfitting to [MASK] token)
```

**Training procedure comparison:**

Autoregressive:
```
Epoch 1:
  Sentence: "The cat sat on the mat"
  Batch 1: input="The", target="cat" (position 1)
  Batch 2: input="The cat", target="sat" (position 2)
  Batch 3: input="The cat sat", target="on" (position 3)
  Batch 4: input="The cat sat on", target="the" (position 4)
  Batch 5: input="The cat sat on the", target="mat" (position 5)
```

Masked:
```
Epoch 1:
  Sentence: "The [MASK] sat on [MASK] mat"
  Batch 1: 
    Position 1 (masked "cat"): input=(full), target="cat"
    Position 4 (masked "the"): input=(full), target="the"
    (All positions at once in one pass!)
```

**Attention differences:**

Autoregressive:
```
position i can attend to: positions [1, 2, ..., i]
position i cannot attend to: positions [i+1, ..., n]
Enforced by causal masking
```

Masked:
```
position i can attend to: positions [1, 2, ..., n]
No masking: all positions see all positions
Bidirectional attention
```

#### 3. STEP-BY-STEP WORKING

**Example: Training on "The cat sat"**

**Autoregressive:**

```
Tokens: [The, cat, sat]

Training iteration 1:
  Forward pass:
    Input: [The]
    Hidden: h_1
    Linear: h_1 @ W → logits for vocab
    softmax(logits) → probabilities
    Target: "cat" (token_id = 456)
  Loss: -log(P("cat" | "The"))
  Backprop: update W, embeddings, attention

Training iteration 2:
  Forward pass:
    Input: [The, cat]
    Hidden: h_2
    Linear: h_2 @ W → logits
    softmax(logits) → probabilities
    Target: "sat" (token_id = 789)
  Loss: -log(P("sat" | "The cat"))
  Backprop: update

Training iteration 3:
  Forward pass:
    Input: [The, cat, sat]
    Hidden: h_3
    Linear: h_3 @ W → logits
    softmax(logits) → probabilities
    Target: [STOP] or next word
  Loss: -log(P([STOP] | "The cat sat"))
  Backprop: update

Note: 3 separate forward passes
      Input grows each iteration
      Recomputation inefficiency (during training)
```

**Masked:**

```
Tokens: [The, cat, sat]
Mask token 1 ("cat"): [The, [MASK], sat]

Training iteration 1:
  Forward pass (ONCE for all positions):
    Input: [The, [MASK], sat]
    All positions compute attention (bidirectional)
    Hidden: [h_1, h_2, h_3]
  
  Loss at position 1 (masked):
    logits_2 = h_2 @ W
    Target: "cat"
    Loss = -log(P("cat" | "The", [MASK], "sat"))
  
  Loss at position 2 (not masked):
    logits_1 = h_1 @ W
    Target: "The" (prediction when token is not masked)
    Loss = -log(P("The" | context))
  
  Loss at position 3 (not masked):
    logits_3 = h_3 @ W
    Target: "sat"
    Loss = -log(P("sat" | context))
  
  Total loss = weighted sum
  Backprop once: update

Note: 1 forward pass for entire sequence
      All positions computed in parallel
      More efficient training
```

#### 4. DIAGRAM

```
AUTOREGRESSIVE (GPT):

Sequence: "The cat sat"
Tokens: [The, cat, sat]

Training:
Step 1: Input=[The]            Target=cat
        Causal mask applied:
        Position 0 sees [0]
        
Step 2: Input=[The, cat]       Target=sat
        Causal mask applied:
        Position 0 sees [0]
        Position 1 sees [0,1]
        
Step 3: Input=[The, cat, sat]  Target=[STOP]
        Causal mask applied:
        Position 0 sees [0]
        Position 1 sees [0,1]
        Position 2 sees [0,1,2]

Inference:
Step 1: Input=[The]            Generate → "cat"
Step 2: Input=[The, cat]       Generate → "sat"
Step 3: Input=[The, cat, sat]  Generate → "on"


MASKED (BERT):

Sequence: "The [MASK] sat"
Tokens: [The, [MASK], sat]

Training:
All positions computed in parallel:
Position 0 (The): attends to [The, [MASK], sat]
Position 1 ([MASK]): attends to [The, [MASK], sat]
Position 2 (sat): attends to [The, [MASK], sat]

Losses:
Position 1 (masked): predict "cat" from [The, [MASK], sat]
Position 0 (not masked): predict "The" from [The, [MASK], sat]
Position 2 (not masked): predict "sat" from [The, [MASK], sat]
Total loss = sum of losses
```

#### 5. PRACTICAL EXAMPLE

**BERT (masked) vs GPT (autoregressive) training:**

Training on 1 epoch of Wikipedia (100B tokens):

BERT approach:
```
Batch size: 256
Sequence length: 512
1 forward pass processes entire batch (512 tokens each)
Tokens per forward pass: 256 × 512 = 131K tokens
Iterations needed: 100B / 131K ≈ 763K iterations
Training time: ~3 weeks (with TPU)
```

GPT approach:
```
Batch size: 256
Sequence length: 1024 (average)
1 forward pass processes 1 token per sequence
Tokens per forward pass: 256 × 1 = 256 tokens (wasteful!)
Alternative: use full batch (recompute attention)
Tokens per forward pass (recomputing): 256 × 512 (avg) ≈ 131K tokens
Same training time as BERT: ~3 weeks

But: GPT uses simpler architecture (less overhead in computation)
      vs BERT more complex (bidirectional attention overhead)
```

**Quality at inference:**

BERT at inference:
- Model trained on masked context
- Can't directly generate (no experience predicting next token)
- Must add generation head or use for classification only

GPT at inference:
- Model trained on next-token prediction
- Naturally generates text
- Can be finetuned easily for other tasks

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand difference in training objectives?
- Can explain why different architectures use different approaches?
- Do you know performance implications?

**Common mistakes:**
- Saying autoregressive is "unidirectional" (correct) but forgetting context
- Thinking masked models can't generate (they can with workarounds)
- Not understanding training efficiency differences
- Confusing the masking token [MASK] with causal masking

**How to stand out:**
- Explain why autoregressive is better for generation (designed for it)
- Discuss bidirectional pretraining benefits for understanding
- Mention that BERT (masked) performs better on classification
- Reference that GPT (autoregressive) performs better on generation
- Note that encoder-decoder (like T5) combines both benefits

#### 7. FOLLOW-UP QUESTIONS

1. "Can you use a BERT model (trained with masked LM) for text generation? What challenges arise?"

2. "If you fine-tune BERT for generation, do you need to train it differently? Would causal masking help?"

3. "Is there a hybrid approach: use masked LM for understanding + autoregressive for generation?"

---

### Question 25: What is model distillation, and how is it used with LLMs?

#### 1. INTUITIVE EXPLANATION

Model distillation is teaching a smaller student model to imitate a larger teacher model.

**Without distillation:**
- Small model trained from scratch on raw data
- Struggles because not enough capacity
- Performance drops significantly

**With distillation:**
- Large teacher model (GPT-4) trained on raw data
- Small student model (2B params) trained to match teacher's outputs
- Student learns patterns from both:
  1. Raw data (like normal training)
  2. Teacher's predictions (learns from expert)
- Performance much better than training from scratch

**Analogy:**
- Distillation: Medical student learning from experienced doctor
- Without distillation: Student learning from textbooks alone
- Doctor shares wisdom, explains reasoning → student learns faster and better

#### 2. FORMAL TECHNICAL EXPLANATION

**Standard knowledge distillation loss:**

```
Loss = α × L_CE(student, true_labels) + (1-α) × L_KL(student, teacher)

Where:
L_CE = cross-entropy loss with true labels
L_KL = KL divergence between student and teacher distributions
α = weight (typically 0.1-0.3)
```

**Attention-based distillation (for transformers):**

```
Loss = L_task + λ₁ × L_attention + λ₂ × L_hidden

Where:
L_task = standard loss (next-token prediction)
L_attention = ||student_attention - teacher_attention||²
L_hidden = ||student_hidden - teacher_hidden||²

Student learns to:
1. Predict correctly (L_task)
2. Have similar attention patterns (L_attention)
3. Have similar hidden representations (L_hidden)
```

**Temperature-based softmax for soft targets:**

```
Student:
  soft_probs = softmax(logits_student / T)
  
Teacher:
  soft_probs = softmax(logits_teacher / T)
  
Loss = KL(soft_probs_student, soft_probs_teacher)

High temperature T:
  Makes distributions softer
  Captures more information from teacher
  Typical: T = 4-20
```

**Stage-wise distillation:**

```
Stage 1: Distill layer 1-6 from teacher
Stage 2: Distill layer 7-12 from teacher
Stage 3: Fine-tune on downstream task

Allows progressive learning
```

#### 3. STEP-BY-STEP WORKING

**Example: Distilling GPT-4 to student model**

```
Setup:
  Teacher: GPT-4 (1.7T params)
  Student: 7B param model (like LLaMA-7B)
  Data: 100B tokens from web
  
Step 1: Prepare data
  Batch: 256 sequences, 512 tokens each
  
Step 2: Generate teacher labels
  For each batch:
    Run through teacher model
    Get logits: [50K vocab size]
    softmax(logits / T=4) → soft probabilities
    Save as target for student

Step 3: Student training iteration
  For each batch:
    Student forward pass:
      input: tokens
      output: logits
    
    Compute soft student probs:
      softmax(logits_student / T=4)
    
    Compute loss:
      L_task = CE(hard_labels, student_logits)
      L_KL = KL(soft_probs_student, soft_probs_teacher)
      L_total = 0.9 × L_task + 0.1 × L_KL
    
    Backprop and update

Step 4: Repeat for 100B tokens
  Takes 2-3 weeks on GPU cluster
  
Step 5: Evaluate
  MMLU benchmark:
    Teacher (GPT-4): 95%
    Student (7B, no distillation): 60%
    Student (7B, with distillation): 75%
  
  Improvement: +15% from distillation!
```

**Comparison: Cold start vs. Distilled**

```
Training from scratch (cold start):
  Epoch 1: 45% accuracy (random parameters)
  Epoch 10: 55% accuracy (slow learning)
  Epoch 100: 65% accuracy
  Plateau: limited by model capacity + data
  
With distillation:
  Start: 60% accuracy (initialized from teacher knowledge!)
  Epoch 10: 70% accuracy (fast learning)
  Epoch 100: 75% accuracy
  Higher plateau: learned from expert teacher
```

#### 4. DIAGRAM

```
Model Distillation Pipeline:

[Teacher Model (Large, trained)]
    ↓
[Run on training data]
    ↓
[Soft targets: P(token | context)]
    ↓
    ↓
[Student Model (Small, random init)]
    ↓
[Training loop]
├─ Forward pass
├─ Compute soft targets: softmax(logits / T)
├─ Loss = CE(hard) + α×KL(soft_student, soft_teacher)
├─ Backprop
└─ Update weights
    ↓
[After 100B tokens]
    ↓
[Trained Student Model]

Student is 200x smaller but 75% quality of teacher
```

#### 5. PRACTICAL EXAMPLE

**Real distillation: DistilBERT**

Teacher: BERT-base (110M params)
Student: DistilBERT (66M params)

Process:
```
1. Train teacher BERT on masked LM
2. Run teacher on corpus, save logits
3. Train student to match teacher outputs
4. Add small supervised loss for fine-tuned task

Results:
  Size: 66M vs 110M (40% smaller)
  Speed: 60% faster inference
  Quality: 97% of BERT performance
  
Trade-off: Tiny quality loss, massive speed gain
```

**Applied to LLMs: Phi by Microsoft**

Teacher: GPT-3.5
Student: Phi-2 (2.7B params)

Process:
```
1. Generate synthetic data with teacher
2. Train small model on teacher-generated data
3. Augment with high-quality curated data
4. Fine-tune on downstream tasks

Results:
  Size: 2.7B params (0.2% of GPT-3.5)
  Speed: 100x faster on consumer GPU
  Quality: Competitive with GPT-3.5 on many tasks (surprising!)
  
Key insight: Don't need model size, need knowledge transfer
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand knowledge distillation concept?
- Can you explain loss functions?
- Do you know when to use distillation?

**Common mistakes:**
- Thinking distillation is just "copying weights" (it's knowledge transfer)
- Not understanding soft targets importance
- Saying distillation always works (requires careful tuning)
- Forgetting that distillation requires teacher to be available

**How to stand out:**
- Explain temperature's role in soft targets
- Discuss attention/hidden layer distillation
- Mention that distillation enables smaller models
- Reference that Phi-2 showed distillation can be very effective
- Note trade-offs: quality loss vs. size/speed gains

#### 7. FOLLOW-UP QUESTIONS

1. "If you distill GPT-4 to a 1B model, what quality loss would you expect? How does this relate to model scale laws?"

2. "Does distillation require the same data as teacher training? Can you distill on different data?"

3. "For a 7B model, would you distill from GPT-4 or fine-tune on task-specific data? When is each better?"

---

### Question 26: What is Mixture of Experts (MoE), and how does it work in models like Mixtral?

#### 1. INTUITIVE EXPLANATION

Mixture of Experts is like having specialist doctors instead of one generalist.

**Normal model:** One neural network handles all inputs (generalist doctor)

**Mixture of Experts:** Multiple small neural networks, each a specialist
- Specialist 1: good at math problems
- Specialist 2: good at language questions
- Specialist 3: good at code generation
- Router: decides which specialist(s) to use for each input

**Advantage:** Specialist doctors do better in their domain, and you use less computation (not all doctors active at once)

**Example:**
- Input: "Solve 2+2"
  - Router says: "Use Specialist 1 (math expert)"
  - Only Specialist 1 processes → fast
  
- Input: "Translate to French"
  - Router says: "Use Specialist 2 (language expert)"
  - Only Specialist 2 processes → fast

#### 2. FORMAL TECHNICAL EXPLANATION

**MoE architecture:**

```
Input x
    ↓
[Router: G(x) = softmax(x × W_router)]
    ↓
Router outputs: probabilities for each expert
    ↓
[Expert 1, Expert 2, ..., Expert K]
    ↓
Output = Σ G_k(x) × Expert_k(x)
         (weighted sum of expert outputs)

Where:
G_k(x) = probability of using expert k
Expert_k(x) = output of expert k
K = number of experts (typically 8-128)
```

**Sparse MoE (Mixtral style):**

```
Router outputs: G(x) = softmax(x × W_router)
Top-k selection: Keep only top k experts (e.g., k=2)
Set other G_k to 0

Output = Σ (top k experts) G_k(x) × Expert_k(x)

Advantage: Only k experts active (sparse)
Computation: 1/K of dense model (if K experts, 1/K used)
Memory: 1/K of dense model
```

**Expert architecture (typically FFN):**

```
Expert_k(x) = max(0, x × W_1^k + b_1^k) × W_2^k + b_2^k
(Standard FFN layer)

Each expert is independent
Parameters per expert ≈ d_model × d_ff (small)
```

**Load balancing (critical for MoE):**

Problem: Routers might learn to use same expert always
Solution: Add auxiliary loss to encourage balanced expert usage

```
Load_balance_loss = λ × Σ (load_k × P_k)²

Where:
load_k = fraction of tokens sent to expert k
P_k = average probability assigned to expert k

Penalizes: expert k being overused
Encourages: balanced distribution
```

#### 3. STEP-BY-STEP WORKING

**Example: Mixtral processing 3 inputs**

```
Model: 8 experts, top-2 routing
Experts: [Math, Language, Code, Visual, Reasoning, Factual, Style, Misc]

Input 1: "What is 2+2?"
  Router: G = softmax([0.2, 0.1, 0.1, 0.05, 0.15, 0.2, 0.1, 0.1])
  Top-2: Math (0.2), Factual (0.2)
  Active experts: [Math, Factual]
  Output = 0.2 × Math(input) + 0.2 × Factual(input)
           + 0×Code(input) + 0×Language(input) + ...
  
  Result: Fast! Only 2/8 experts compute

Input 2: "Translate to French"
  Router: G = softmax([0.05, 0.4, 0.1, 0.05, 0.1, 0.15, 0.1, 0.05])
  Top-2: Language (0.4), Factual (0.15)
  Active experts: [Language, Factual]
  Output = 0.4 × Language(input) + 0.15 × Factual(input)
  
  Result: Fast! Different expert from input 1

Input 3: "Write Python code"
  Router: G = softmax([0.05, 0.1, 0.5, 0.05, 0.05, 0.1, 0.05, 0.05])
  Top-2: Code (0.5), Language (0.1)
  Active experts: [Code, Language]
  Output = 0.5 × Code(input) + 0.1 × Language(input)
```

**Training MoE:**

```
1. Initialize 8 experts randomly
2. Initialize router randomly
3. For each batch:
   - Forward pass: route and use experts
   - Compute task loss: next-token prediction
   - Compute load balance loss: encourage balanced usage
   - Total loss = task_loss + 0.01 × load_balance_loss
   - Backprop: update all experts + router
```

#### 4. DIAGRAM

```
Input x
    ↓
[Router Network: x × W_router]
    ↓
[Softmax: G = [0.15, 0.25, 0.08, 0.07, 0.12, 0.20, 0.10, 0.03]]
    ↓
[Select top-2: indices [1, 5]]
    ↓
[Expert 0]: 0× (not selected)
[Expert 1]: 0.25 × Expert_1(x) ← selected
[Expert 2]: 0× (not selected)
...
[Expert 5]: 0.20 × Expert_5(x) ← selected
...
    ↓
[Sum weighted outputs]
    ↓
Output = 0.25×Expert_1(x) + 0.20×Expert_5(x)

Computation:
Dense FFN (all active): 8 FFN layers
MoE (top-2): 2 FFN layers
Speedup: 4x for same model "size"
```

#### 5. PRACTICAL EXAMPLE

**Mixtral 8x7B model:**

Architecture:
```
8 experts (each 7B params)
Top-2 routing
Sparse: only 2/8 experts active per token
Effective size: equivalent to 12B dense model
  (not 56B because sparse)
```

Comparison:
```
Model | Size | FLOPs per token | Speed | Quality
Dense 12B | 12B | 12×d² | 1x | Good
MoE 8×7B | 8×7B weights, uses 2×7B | 2×d² | 6x faster | Better

Why MoE wins:
- Same number of active FLOPs as 2B model
- But benefits from 8 different experts
- Experts specialize, improve quality
- Total parameters = 8×7B, but activation = 2×7B
- Trade-off: inference memory is still 8×7B (load all experts)
```

**Real results (Mixtral-8x7B from Mistral):**

```
Quality:
  Mixtral-8×7B: ~GPT-3.5 level (competitive)
  Cost: 8B tokens cheaper (fewer FLOPs)
  Speed: 4x faster than dense equivalent
  
Inference memory:
  Dense 56B: 112 GB VRAM
  Mixtral 56B: 112 GB VRAM (must load all experts)
  
Training:
  Dense 56B: Train everything
  Mixtral 56B: Train all experts + router (same cost)
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand expert specialization?
- Can you explain routing mechanism?
- Do you know training challenges?

**Common mistakes:**
- Thinking MoE reduces memory (it doesn't, all experts loaded)
- Saying MoE is "always faster" (depends on implementation)
- Not understanding load balancing problem (essential!)
- Confusing with quantization/distillation (different techniques)

**How to stand out:**
- Explain sparse activation benefits
- Discuss load balancing auxiliary loss
- Mention that experts learn complementary skills
- Reference that MoE trades inference speed for training complexity
- Note that inference memory is still high (all experts loaded)

#### 7. FOLLOW-UP QUESTIONS

1. "MoE requires all expert weights loaded in memory. For Mixtral 8×7B, how much VRAM vs. a dense 12B model?"

2. "If top-k=1, what happens? Is the load balancing loss still needed?"

3. "Can you do dynamic top-k: use more experts for hard examples, fewer for easy ones?"

