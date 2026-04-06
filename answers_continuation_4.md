---

### Question 19: What are logits, and how are they used in text generation?

#### 1. INTUITIVE EXPLANATION

Logits are raw scores from the neural network before converting to probabilities. Think of them as "how much the model likes each word".

If the model outputs logits [2.5, 1.2, -0.3, 3.1, 0.8], it's saying:
- "I really like token 4 (score 3.1)"
- "I quite like token 1 (score 2.5)"
- "I don't like token 3 (score -0.3)"

We then convert these scores to probabilities (using softmax): [0.25, 0.15, 0.02, 0.45, 0.13]

Finally, we sample from these probabilities to pick the next token.

Logits are crucial because they're where the model outputs its "opinion" before any post-processing.

#### 2. FORMAL TECHNICAL EXPLANATION

**Definition:**

Logits are unnormalized log-probabilities from the final linear layer:

```
logits = hidden_state @ W_out + b_out
logits shape: [batch, seq_len, vocab_size]
```

For a single position:
```
logits ∈ ℝ^vocab_size  (one score per token)
```

**Converting logits to probabilities:**

```
P(token) = softmax(logits) = exp(logit_i) / Σ exp(logit_j)
```

**Why logits instead of probabilities:**

1. **Numerical stability**: exp(logits) can overflow, softmax has tricks
2. **Loss computation**: Cross-entropy uses logits directly
3. **Faster inference**: Don't compute softmax until needed
4. **Post-processing**: Can apply temperature, masking before softmax

**Temperature application:**

```
P_temperature(token) = softmax(logits / temperature)
```

Low temperature: amplifies logits, sharpens distribution
High temperature: dampens logits, flattens distribution

**Log probabilities:**

```
log_probs = logits - logsumexp(logits)  [numerically stable]
```

Used for computing loss without numerical issues.

#### 3. STEP-BY-STEP WORKING

**Example: Generating "The cat sat"**

```
Step 1: Model processes "The cat" (input sequence)
  Hidden state at position 2: h_2 (4096-dim for GPT-4)

Step 2: Final linear layer
  logits = h_2 @ W_out + b_out
  logits shape: [50257] (vocab size for GPT-2)
  logits = [2.5, 0.3, -1.2, 3.1, 1.8, ..., -0.5]

Step 3: Top logits (highest scores)
  "sat": 3.1 (highest)
  "jumped": 2.5
  "walked": 1.8
  "ran": 0.3
  "is": -1.2
  ...

Step 4: Convert to probabilities
  P(sat) = exp(3.1) / Σ exp(logits)
         = 22.3 / (22.3 + 12.2 + 6.0 + 1.1 + 0.3 + ...)
         ≈ 0.35

  P(jumped) = exp(2.5) / Σ ≈ 0.20
  P(walked) = exp(1.8) / Σ ≈ 0.10
  P(ran) = exp(0.3) / Σ ≈ 0.02
  P(is) = exp(-1.2) / Σ ≈ 0.001
  ...

Step 5: Sample next token
  Random sample from distribution
  35% chance: "sat"
  20% chance: "jumped"
  10% chance: "walked"
  Result: Sampled "sat" (with 35% probability)

Step 6: Append to sequence
  Sequence now: ["The", "cat", "sat"]
  Repeat from step 1 for next token
```

#### 4. DIAGRAM

```
Input: "The cat"
    ↓
[Transformer Processing] → Hidden state h_t
    ↓
[Linear Layer: W_out, b_out]
    ↓
Raw logits: [2.5, 0.3, -1.2, 3.1, 1.8, ...]
    ↓
┌─ Apply temperature (optional)
│  logits_scaled = logits / temperature
│
├─ Apply masking (optional)
│  logits[forbidden_tokens] = -∞
│
├─ Apply top-k/top-p (optional)
│  logits[not_in_top_k] = -∞
│
└─ Softmax
   probabilities = exp(logits) / sum(exp(logits))
                 = [0.35, 0.02, 0.0001, 0.45, 0.13, ...]
    ↓
Sample from distribution
    ↓
Next token: "sat" (sampled with 45% probability, but shown as 0.45 above)

Result: "The cat sat"
```

#### 5. PRACTICAL EXAMPLE

**Computing loss during training:**

During training:
```
Input: "The cat"
True next token: "sat" (token_id = 24591)

Forward pass:
  logits = model("The cat")  # [50257] shaped tensor
  Example: [2.5, 0.3, ..., 0.8, ...]
           where position 24591 has logit 2.3

Loss computation:
  loss = -log(softmax(logits)[24591])
       = -log(exp(2.3) / Σ exp(logits))
       
  If softmax(logits)[24591] = 0.15:
    loss = -log(0.15) ≈ 1.9
    
  Model learns to increase logit at position 24591
```

**At inference:**

```
Generation: "The cat"
  logits = model("The cat")
  probabilities = softmax(logits)
  
  Greedy (argmax): pick token with highest logit
    max(logits) = position 3 (logit 3.1) → token "sat"
    
  Sampling with T=0.7:
    logits_scaled = logits / 0.7
    probabilities_scaled = softmax(logits_scaled)
    Sample from scaled distribution
    Might pick "sat" or "jumped"
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand logits vs. probabilities?
- How does temperature affect logits?
- How is loss computed from logits?

**Common mistakes:**
- Confusing logits with probabilities
- Thinking logits must be in [0,1] (they're unbounded)
- Not understanding why we use logits instead of probabilities
- Saying logits are "scores" without explaining (they're log-odds)

**How to stand out:**
- Explain that logits are log-probabilities (unnormalized)
- Discuss numerical stability: why softmax is computed carefully
- Mention that logits before softmax enable temperature scaling
- Reference that loss functions (cross-entropy) work directly with logits
- Note that beam search operates on log-probabilities (logits)

#### 7. FOLLOW-UP QUESTIONS

1. "Why compute logits then softmax to get probabilities, instead of directly outputting probabilities? What breaks?"

2. "For beam search, why do we work with log-probabilities instead of probabilities?"

3. "If logit[token] = 5.0, what's the probability approximately? How does temperature change it?"

---

### Question 20: What are skip connections (residual connections) in Transformers?

#### 1. INTUITIVE EXPLANATION

Skip connections (residual connections) allow information to flow directly from input to output without going through layers. They're like a shortcut or bypass.

In a deep network without them: Input → Layer1 → Layer2 → ... → Layer96 → Output
Each layer can change the signal significantly, and after many layers, the original signal gets lost.

With skip connections: Each layer sees both the output of the previous layer AND the original input (through the skip).
This preserves the original information and makes training much easier.

It's like having a master copy of the instructions that every worker can reference, instead of only passing modified instructions down the line.

#### 2. FORMAL TECHNICAL EXPLANATION

**Standard residual connection:**

```
x_in = input
x_out = x_in + f(x_in)

Where f(x_in) is the transformation (attention, FFN, etc.)
```

**Key insight:**

In backpropagation:
```
∂L/∂x_in = ∂L/∂x_out × (∂x_out/∂x_in)
         = ∂L/∂x_out × (1 + ∂f/∂x_in)
```

The "1" term ensures gradients flow directly through the skip connection, preventing vanishing gradients.

**Without skip connections:**

```
∂L/∂x_in = ∂L/∂x_out × ∂f/∂x_in

If |∂f/∂x_in| < 1 (typical): gradient shrinks with depth
With 96 layers: gradient ≈ (gradient) × (< 1)^96 ≈ 0 (vanishes!)
```

**With skip connections:**

```
∂L/∂x_in = ∂L/∂x_out × (1 + ∂f/∂x_in)

Even if ∂f/∂x_in is small, the "+1" ensures gradient flows
With 96 layers: gradient ≈ ∂L/∂x_out (doesn't vanish!)
```

**Residual learning interpretation:**

Instead of learning f(x) = output:
- Learn f(x) = residual = (output - input)
- This is easier: the network learns "what to add" not "what to output"
- Most layers learn small residuals, a few learn significant changes

**Mathematical property:**

```
x_L = x_0 + Σ(f_i(x_{i-1}))  (unrolling residuals)
```

The final output is the initial input plus a sum of small residuals.

#### 3. STEP-BY-STEP WORKING

**Example: Processing through 2 blocks with/without residuals**

Input: x_0 = [1, 2, 3] (representation of "The")

**Without residual connections:**

```
Block 1:
  x_1 = attention(x_0) = [0.8, 1.9, 2.9]
  Loses some information from x_0

Block 2:
  x_2 = attention(x_1) = [0.6, 1.5, 2.5]
  Lost more information, drifting from original

Result: [0.6, 1.5, 2.5]
Loss from x_0: [1-0.6, 2-1.5, 3-2.5] = [0.4, 0.5, 0.5] (significant change)
```

**With residual connections:**

```
Block 1:
  attn_out = attention(x_0) = [0.8, 1.9, 2.9]
  x_1 = x_0 + attn_out = [1 + 0.8, 2 + 1.9, 3 + 2.9]
                        = [1.8, 3.9, 5.9]
  
  ffn_out = ffn(x_1) = [0.1, 0.2, 0.1]
  x_1_final = x_1 + ffn_out = [1.8 + 0.1, 3.9 + 0.2, 5.9 + 0.1]
                             = [1.9, 4.1, 6.0]

Block 2:
  attn_out = attention(x_1_final) = [0.05, 0.08, 0.06]
  x_2 = x_1_final + attn_out = [1.9 + 0.05, 4.1 + 0.08, 6.0 + 0.06]
                              = [1.95, 4.18, 6.06]
  
  ffn_out = ffn(x_2) = [0.02, 0.03, 0.02]
  x_2_final = x_2 + ffn_out = [1.97, 4.21, 6.08]

Result: [1.97, 4.21, 6.08]
Preserves original x_0 information: still contains base [1, 2, 3] structure
```

**Gradient flow comparison:**

Without residuals:
```
∂L/∂x_0 depends on: ∂(attn2) × ∂(attn1) (product of gradients)
If each |∂ < 0.5|: ∂L/∂x_0 ≈ 0 (vanished)
```

With residuals:
```
∂L/∂x_0 = ∂L/∂x_2 × (1 + ∂f_2) × (1 + ∂f_1)
        ≈ ∂L/∂x_2 × 1 × 1 = ∂L/∂x_2 (direct gradient flow!)
```

#### 4. DIAGRAM

```
WITHOUT RESIDUAL CONNECTIONS:

x_0 (input)
  ↓
[Layer 1: Attention]
  ↓
x_1 = f_1(x_0)  (information lost from x_0)
  ↓
[Layer 2: FFN]
  ↓
x_2 = f_2(x_1)  (information lost from x_1)
  ↓
[Layer 3: Attention]
  ↓
x_3 = f_3(x_2)  (information lost, accumulates)
  ↓
Output: Very different from x_0


WITH RESIDUAL CONNECTIONS:

x_0 (input)
  ↓─────────────────────────┐
  ↓                         │
[Layer 1: Attention]        │
  ↓                         │
f_1(x_0) + x_0  ←───────────┘
  ↓
x_1 ──────────────────────┐
  ↓                       │
[Layer 2: FFN]            │
  ↓                       │
f_2(x_1) + x_1  ←─────────┘
  ↓
x_2 ──────────────────────┐
  ↓                       │
[Layer 3: Attention]      │
  ↓                       │
f_3(x_2) + x_2  ←─────────┘
  ↓
Output: Preserves information from x_0
        (original signal still flows)
```

#### 5. PRACTICAL EXAMPLE

**Training GPT-3 (96 layers) with/without residuals:**

Without residuals:
- Layer 1-10: Good gradient flow
- Layer 50: Gradients become tiny
- Layer 96: Gradients ≈ 0 (can't train)
- Result: Deep layers learn nothing, model acts like 10-layer network
- Training unstable, diverges

With residuals:
- Layer 1-96: All layers receive meaningful gradients
- Each layer can learn
- Deeper layers refine the representation
- Training stable and fast
- Model actually uses all 96 layers

**Performance:**
- Without residuals: 10-layer-equivalent performance
- With residuals: true 96-layer performance, much better

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand the vanishing gradient problem?
- Why are residuals specifically called "residual"?
- How do they enable deep networks?

**Common mistakes:**
- Thinking residuals are just "addition" (they solve gradient problem)
- Not explaining the mathematical gradient flow
- Confusing residuals with attention
- Saying "residuals enable deeper networks" without explaining why

**How to stand out:**
- Explain the gradient flow perspective
- Discuss that residuals learn "what to add" not "what to output"
- Mention that residuals enable networks to be much deeper (96 layers vs. 10)
- Reference that residuals are essential for stable training
- Note that layer normalization + residuals = stable deep training

#### 7. FOLLOW-UP QUESTIONS

1. "Why does x + f(x) help gradients but not change the function capacity? Shouldn't it reduce expressiveness?"

2. "Residuals preserve the input through layers. Does this help or hurt the model's ability to transform information dramatically?"

3. "If you remove skip connections from BERT, what layer depth can you train? Why?"

---

### Question 21: What is the difference between open-source and closed-source LLMs? When would you choose one over the other?

#### 1. INTUITIVE EXPLANATION

**Open-source** (LLaMA, Mistral, Falcon): You have the model weights. You can run it yourself, fine-tune it, inspect it, deploy it.

**Closed-source** (GPT-4, Claude): You access through API. You don't have weights. You can't inspect internals or fine-tune on your own.

**Analogy:**
- Open-source: Like buying a car you can take apart and modify
- Closed-source: Like renting a taxi service

**Trade-offs:**

Open-source:
- ✅ Full control, can fine-tune
- ✅ Run locally, no API costs
- ✅ Privacy: data stays in-house
- ❌ Maintenance burden, lower quality (usually)
- ❌ Less capable models (LLaMA-70B vs GPT-4)

Closed-source:
- ✅ Best performance (GPT-4 is best)
- ✅ No maintenance, always improving
- ✅ Easy to use (API)
- ❌ Expensive per token
- ❌ No control, privacy concerns, rate limits

#### 2. FORMAL TECHNICAL EXPLANATION

**Open-source model characteristics:**

- **Accessibility**: Model weights publicly available (HuggingFace)
- **Cost structure**: One-time (download) or compute cost (self-hosted)
- **Customization**: Fine-tuning, quantization, distillation possible
- **Quality**: Typically 10-30% behind state-of-the-art
- **License**: Apache 2.0, OpenRAIL, etc. (check terms)

**Closed-source model characteristics:**

- **Access model**: API access only, no weights available
- **Cost structure**: Per-token pricing (usually $0.0005-$0.03 per 1K tokens)
- **Updates**: Model improves without your work
- **Quality**: State-of-the-art (GPT-4, Claude)
- **SLA**: Uptime guarantees, support

**Performance comparison (as of 2024):**

| Model | Type | Performance | Cost | Latency | Control |
|---|---|---|---|---|---|
| GPT-4 | Closed | 90/100 | High | Varies | None |
| Claude 3 Opus | Closed | 88/100 | High | Fast | None |
| Mistral Large | Open | 75/100 | Low | Fast | Full |
| LLaMA-70B | Open | 70/100 | Low | Slow | Full |

**Deployment options:**

Open-source:
```
HF Download → Run locally (GPU needed)
         → Use vLLM/TensorRT-LLM (optimized)
         → Deploy to cloud (AWS, GCP)
         → Fine-tune on own data
```

Closed-source:
```
API key → Make HTTP requests → Pay per token
         → Queue/rate limits managed by provider
         → No control over deployment
```

#### 3. STEP-BY-STEP WORKING

**Decision matrix: Open vs. Closed**

```
Project requirements:
1. Performance needed: (High/Medium/Low)
2. Budget: (Unlimited/Limited)
3. Privacy: (Sensitive/Public OK)
4. Customization: (Need fine-tuning/Use as-is)
5. Scale: (Millions of tokens/day or thousands)

Example 1: Production chatbot for public company
1. Performance: Medium (doesn't need GPT-4 level)
2. Budget: Limited ($1K/month max)
3. Privacy: Not sensitive (public FAQ)
4. Customization: Want to fine-tune on company docs
5. Scale: 100K tokens/day

Decision tree:
  Privacy sensitive? → No
  Scale huge? → No (100K tokens)
  Need best performance? → No
  Want fine-tuning? → Yes!
  
  Result: Use open-source (LLaMA-13B fine-tuned)
  Cost: $100 setup + $50/month GPU
  vs. Closed: $100-200/month API costs

Example 2: Enterprise Q&A on sensitive documents
1. Performance: High (must be accurate)
2. Budget: Unlimited
3. Privacy: Very sensitive (HIPAA)
4. Customization: Must not leak training data
5. Scale: 500K tokens/day

Decision tree:
  Privacy sensitive? → Yes!
  Can use cloud API? → No
  Need highest performance? → Yes
  
  Result: Use open-source (Mistral 7B) self-hosted
  Cost: $5K setup + $500/month compute
  Benefit: Full control, data stays in-house
```

#### 4. DIAGRAM

```
DECISION TREE: Open vs. Closed Source

Start: Need an LLM?
    ↓
[Is performance critical? (>85% accuracy required)]
    ├─ YES → [Does budget allow $0.03/token?]
    │        ├─ YES → Use Closed (GPT-4, Claude)
    │        └─ NO → Fine-tune open-source (LLaMA-70B)
    │
    └─ NO → [Is privacy critical?]
             ├─ YES → Self-host open-source
             │
             └─ NO → [Scale > 1M tokens/day?]
                      ├─ YES → Closed-source API cheaper
                      └─ NO → Open-source is more cost-effective
```

#### 5. PRACTICAL EXAMPLE

**Comparing implementations:**

**Scenario: Customer support chatbot for SaaS company**

**Option A: Closed-source (GPT-4 via API)**
```
Setup:
  - OpenAI API key ($20/month minimum)
  - Prompt engineering (2 days)
  
Monthly costs:
  - API calls: $500 (100K tokens/day)
  - No compute: $0
  - Support/updates: Included
  Total: $500/month

Pros:
  - Best quality (99% satisfaction)
  - No maintenance
  - Updates automatic
  
Cons:
  - Expensive at scale
  - No fine-tuning on company docs
  - Rate limits during peak
```

**Option B: Open-source (Mistral 7B self-hosted)**
```
Setup:
  - Download Mistral 7B (3 days)
  - Fine-tune on company FAQ (1 week)
  - Deploy on GPU machine (1 day)
  
Monthly costs:
  - GPU compute: $200 (AWS A10 24/7)
  - Maintenance: 4 hours/month ($200 contractor)
  - Storage: $10
  Total: $410/month

Pros:
  - Cheaper than GPT-4
  - Customized to company voice
  - No rate limits
  
Cons:
  - Lower quality (92% satisfaction)
  - Maintenance burden
  - Need expertise to debug
```

**Analysis:**
- Break-even: >200K tokens/day
- If < 100K tokens/day: Open-source wins (cost)
- If > 500K tokens/day: Open-source wins (API costs explode)
- If quality critical: Closed-source (GPT-4)
- If data sensitive: Open-source (self-hosted)

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand trade-offs?
- Can you make business decisions?
- Do you know deployment implications?

**Common mistakes:**
- Saying "always use open-source" (ignores quality/cost trade-offs)
- Saying "always use GPT-4" (ignores budget/privacy)
- Not understanding that open-source requires maintenance
- Overestimating open-source quality (LLaMA-70B still lags GPT-3.5)

**How to stand out:**
- Discuss fine-tuning benefits of open-source
- Mention that open-source is rapidly improving (better models released monthly)
- Reference cost models: per-token pricing vs. compute hours
- Discuss privacy/compliance requirements
- Note that many companies use hybrid (90% open-source, 10% GPT-4 for hard cases)

#### 7. FOLLOW-UP QUESTIONS

1. "Open-source models are catching up fast. At what point does open-source become strictly better than closed?"

2. "If you fine-tune an open-source model on proprietary data, can you still deploy/sell it? What about licensing?"

3. "For a high-frequency API (millions of tokens/day), is closed-source or self-hosted open-source cheaper? Do the math."

---

### Question 22: What is the difference between encoder-only, decoder-only, and encoder-decoder Transformer architectures?

#### 1. INTUITIVE EXPLANATION

Three types of transformers for different jobs:

**Encoder-only** (BERT): Reads and understands text
- Takes input: "excellent movie, very entertaining"
- Outputs: "This is positive"
- Good for: classification, NER, sentiment analysis
- Bidirectional: sees whole sentence at once

**Decoder-only** (GPT): Generates text
- Takes input: "Once upon a time"
- Outputs: "there lived a prince..."
- Good for: text generation, chat, reasoning
- Causal: only sees past tokens (because generating future)

**Encoder-decoder** (T5): Transforms input to output
- Takes input: "translate to French: Hello"
- Outputs: "Bonjour"
- Good for: translation, summarization, Q&A
- Best of both: reads full input, then generates output

**Analogy:**
- Encoder-only: Reading comprehension (understand given text)
- Decoder-only: Creative writing (generate from prompt)
- Encoder-decoder: Translation (read source language, write target language)

#### 2. FORMAL TECHNICAL EXPLANATION

**Encoder-only (BERT, RoBERTa):**

```
Architecture:
Input → Tokenization → Embedding + PE → 
[Attention (bidirectional)] × 12 layers →
[FFN] × 12 layers →
[CLS] token representation → Classification head

Attention: Full bidirectional (position i sees all j ≤ seq_len)
Loss: Masked Language Modeling (predict masked tokens)
Output: Contextual representations (used for downstream tasks)

Input: "The [MASK] sat on the mat"
Output: Representations for each token + classification logits
```

**Decoder-only (GPT, GPT-2, GPT-3):**

```
Architecture:
Input → Tokenization → Embedding + PE → 
[Self-Attention (causal)] × 96 layers →
[FFN] × 96 layers →
[Linear projection] to vocab →
Softmax → Next token prediction

Attention: Causal masking (position i sees j ≤ i only)
Loss: Language Modeling (predict next token)
Output: Token probabilities for generation

Input: "The cat sat"
Output: Probabilities for token after "sat"
```

**Encoder-decoder (T5, BART, mT5):**

```
Architecture:
Encoder:
  Input → Embedding + PE → 
  [Self-Attention (bidirectional)] × 6 layers →
  [FFN] × 6 layers →
  Encoder output

Decoder:
  Encoder output + Output input → Embedding + PE →
  [Self-Attention (causal)] × 6 layers →
  [Cross-Attention to encoder] × 6 layers →
  [FFN] × 6 layers →
  [Linear to vocab] →
  Softmax

Loss: Seq2seq loss (predict target sequence given source)

Input: "summarize: Long article text..."
Output: Probabilities for each token in summary
```

**Key architectural differences:**

| Property | Encoder-only | Decoder-only | Encoder-decoder |
|---|---|---|---|
| **Attention** | Bidirectional | Causal | Bidirectional + Causal |
| **Input** | Can see all tokens | Can see past tokens | Encoder sees all, Decoder sees past |
| **Efficiency** | Good (bidirectional) | Medium (causal slow) | Good (encoder parallel) |
| **Training** | Masked LM | Next token prediction | Seq2seq |
| **Tasks** | Understanding | Generation | Translation |

#### 3. STEP-BY-STEP WORKING

**Encoder-only example: BERT sentiment analysis**

```
Input: "excellent movie, very entertaining"
Tokens: [excellent, movie, very, entertaining]

Forward pass:
1. Embedding + PE
2. Attention block 1:
   - All tokens can attend to all tokens (bidirectional)
   - "excellent" attends to all, learns it's positive
   - "movie" attends to all, learns it's being modified
3. Attention block 2-12:
   - Increasingly abstract representations
   - Final [CLS] token accumulates sentence meaning
4. Classification head:
   - [CLS] representation → logits → softmax
   - Output: [0.05, 0.95] → "Positive"

Why bidirectional works:
- We have the full input (not generating)
- Can look back and forward for context
- More powerful than causal
```

**Decoder-only example: GPT text generation**

```
Input: "Once upon a time"
Tokens: [Once, upon, a, time]

Forward pass (token-by-token):
1. Embedding + PE
2. Attention block 1:
   - "Once" attends to [Once] only
   - "upon" attends to [Once, upon] only
   - "a" attends to [Once, upon, a] only
   - "time" attends to [Once, upon, a, time] only
   - (Causal masking)
3. Attention block 2-96:
   - Each token sees only previous tokens
4. Linear to vocab:
   - Logits for next token after "time"
   - Sample: "there" (probability 0.25)

Output: "Once upon a time there"

Why causal (not bidirectional):
- Generates token-by-token
- At inference, future tokens don't exist yet
- Must learn to predict from past only
- Training with causal = inference uses same mechanism
```

**Encoder-decoder example: T5 translation**

```
Input: "translate to French: Hello world"

ENCODER:
Tokens: [translate, to, French, :, Hello, world]
1. Embedding + PE
2. Attention (bidirectional): all see all
3. Output: [enc_0, enc_1, enc_2, enc_3, enc_4, enc_5]
   (representations of input words)

DECODER:
1. Start token: <bos>
   - Cross-attention: Can attend to all encoder output
   - Self-attention (causal): Only attends to <bos>
2. First output token: Sample "Bonjour"
   - Self-attention: attends to [<bos>, Bonjour]
   - Cross-attention: attends to encoder output
3. Second output token: Sample "monde"
   - Self-attention: attends to [<bos>, Bonjour, monde]
   - Cross-attention: attends to encoder output
4. Until <eos> token

Output: "Bonjour monde"

Why encoder-decoder:
- Encoder reads full input (needs bidirectional)
- Decoder generates output (needs causal)
- Both are necessary for seq2seq tasks
```

#### 4. DIAGRAM

```
ENCODER-ONLY (BERT):
Input Text
    ↓
[Embedding + PE]
    ↓
[Bidirectional Attention × 12]
├─ Token i attends to all j
├─ All tokens see full context
└─ Supports understanding
    ↓
[FFN × 12]
    ↓
[Token representations + [CLS] for classification]

Output: Representations, not text


DECODER-ONLY (GPT):
Input Text
    ↓
[Embedding + PE]
    ↓
[Causal Attention × 96]
├─ Token i attends to j≤i only
├─ Each token sees only past
└─ Supports generation
    ↓
[FFN × 96]
    ↓
[Linear to vocab + Softmax]
    ↓
[Next token probabilities]

Output: Generated text


ENCODER-DECODER (T5):
Input Text
    ↓
ENCODER:
[Bidirectional Attention × 6]
├─ Reads full input
└─ Encoder outputs
    ↓
    ↓ Cross-Attention
    ↓
DECODER:
[Causal Attention × 6]
├─ Generates token-by-token
└─ Uses encoder context
    ↓
[Linear to vocab + Softmax]
    ↓
[Generated output]
```

#### 5. PRACTICAL EXAMPLE

**Three models on same task: Summarization**

**Encoder-only (BERT) for summarization:**
- Not designed for generation
- Would need classifier that selects important sentences (extractive)
- Limitation: Can only extract, not create new summary
- Quality: OK (60% satisfied)

**Decoder-only (GPT-3) for summarization:**
- Input: "summarize: [long article]"
- Generates abstractive summary
- Good at rephrasing
- Quality: Good (85% satisfied)

**Encoder-decoder (T5) for summarization:**
- Encoder reads article
- Decoder generates summary
- Both bidirectional (encoder) and causal (decoder)
- Quality: Best (90% satisfied)

**Why T5 best:**
- Encoder: Full access to article context
- Decoder: Generates abstractive summary
- Designed for exactly this task

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand architectural differences?
- Can you choose right architecture for task?
- Why does each architecture exist?

**Common mistakes:**
- Saying all transformers are the same
- Not understanding why causal masking exists
- Thinking encoder-only models can generate (they can't easily)
- Overcomplicating encoder-decoder (it's just both!)

**How to stand out:**
- Explain attention patterns (bidirectional vs. causal)
- Discuss efficiency: encoder is faster (bidirectional parallel), decoder slower (sequential)
- Mention training objectives: MLM vs. LM vs. Seq2seq
- Reference task-architecture alignment
- Note that newer models often use decoder-only (GPT) because it's simpler

#### 7. FOLLOW-UP QUESTIONS

1. "Can you use a decoder-only model (GPT) for classification? How would you adapt it?"

2. "T5 has 6 encoder + 6 decoder layers. Would 12 encoder layers be better? What about 0 encoder + 12 decoder?"

3. "Why did most new large models (GPT-3, GPT-4, Claude, LLaMA) choose decoder-only instead of encoder-decoder like T5?"

