# AI Engineering Interview Answers

## Section 1: Foundation Models & LLMs

---

### Question 1: What are foundation models, and how have they changed AI engineering?

#### 1. INTUITIVE EXPLANATION

Foundation models are massive neural networks trained on enormous amounts of unlabeled data from the internet. They learn general patterns about language, images, and reasoning. The key insight is that instead of training separate models for each task, we train one giant model and then adapt it for many tasks. It's like teaching a general-purpose AI student instead of hiring specialists for each job.

The shift changed everything: before, you needed thousands of labeled examples for each task. Now, with foundation models, you can solve problems with just a few examples or simple instructions. This democratized AI—companies that couldn't train models from scratch could now build AI products.

#### 2. FORMAL TECHNICAL EXPLANATION

A foundation model is a large-scale neural network (typically transformer-based) trained on diverse, unlabeled data via self-supervised learning objectives:

**Core Definition:**
- **Size**: Billions of parameters (GPT-3: 175B, LLaMA-70B: 70B)
- **Training**: Causal language modeling (next-token prediction) on internet-scale data
- **Transfer Learning**: Fine-tuned or adapted for downstream tasks
- **Mathematical Framework**:
  - Loss function: L = -∑ log P(t_i | t_1...t_{i-1}; θ)
  - Where t_i is the i-th token, θ are model parameters
  - Trained on 10^12 to 10^13 tokens of text

**Key properties:**
- Emergent capabilities: abilities that appear spontaneously at scale
- In-context learning: adapting to tasks via prompt examples without parameter updates
- Generalization: performs well on unseen tasks due to broad pretraining

#### 3. STEP-BY-STEP WORKING

1. **Pretraining Phase**:
   - Collect diverse text data (books, web pages, code)
   - Tokenize into subword units (BPE, SentencePiece)
   - Train on next-token prediction: model sees tokens 1-N, predicts N+1
   - Use distributed training across thousands of GPUs
   - Optimize with Adam, learning rate scheduling, gradient accumulation
   - Continue until loss plateaus (hundreds of billions of tokens)

2. **Downstream Adaptation**:
   - Fine-tune on task-specific labeled data OR
   - Use prompt engineering (zero-shot, few-shot) to guide behavior
   - Or use RLHF to align outputs with human preferences

3. **Inference**:
   - User provides prompt
   - Model generates tokens autoregressively
   - Each token uses KV cache to avoid recomputing attention
   - Stop at end-of-sequence token or max length

#### 4. DIAGRAM

```
[Internet Scale Data] → [Tokenization] → [Transformer Architecture]
                            ↓              ↓
                    [BPE/SentencePiece]  [Self-Attention Layers]
                                          [Feed-Forward Networks]
                                          [Layer Norm]
                                          ↓
                        [Foundation Model (175B params)]
                              ↙      ↓      ↘
                    [Fine-tune]  [Prompt]  [RLHF]
                         ↓           ↓        ↓
                    [Task Model] [In-Context] [Aligned Model]
```

#### 5. PRACTICAL EXAMPLE

**Before Foundation Models (2018):**
- Need 5,000 labeled examples → Train BERT from scratch → Deploy sentiment classifier
- Takes weeks, expensive data annotation, model only works for sentiment

**After Foundation Models (2023):**
- Use GPT-4 with zero examples: "Classify this review: [review]"
- Or few-shot: Show 2-3 examples, model generalizes
- Same model handles sentiment, summarization, classification, translation

**Real production impact:**
- OpenAI's API: One model, thousands of tasks
- Stripe uses GPT-4 for fraud detection (vs. training custom models)
- Jasper AI: Entire writing assistant built on fine-tuned GPT-3

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand the shift from task-specific to general models?
- Can you articulate the business/technical implications?
- Do you know the limitations (hallucination, bias, cost)?

**Common mistakes:**
- Saying "foundation models can do anything"—they hallucinate, have knowledge cutoffs
- Not mentioning the cost implications (GPT-4 API calls expensive)
- Ignoring the environmental/compute footprint

**How to stand out:**
- Mention emergence: capabilities appear at scale without explicit training
- Discuss the transition from supervised → self-supervised learning
- Reference specific trade-offs: accuracy vs. latency vs. cost
- Mention that many "AI products" today are fine-tuned or prompt-engineered foundation models, not custom models

#### 7. FOLLOW-UP QUESTIONS

1. **Emergence in foundation models**: "We see that models gain reasoning ability only after 300B+ parameters. Why do you think these abilities don't emerge linearly? What architectural properties enable sudden capability jumps?"

2. **Foundation model limitations**: "GPT-4 sometimes fails at simple math or contradicts itself. If it's trained on internet-scale data and fine-tuned with RLHF, why aren't these fixed? What would you change?"

3. **Scaling laws and economics**: "If we know foundation model performance follows power laws (loss ∝ 1/N), and a 10x larger model costs 100x more to train, at what point does accuracy improvement not justify the cost?"

---

### Question 2: What is a Large Language Model (LLM), and how does it work?

#### 1. INTUITIVE EXPLANATION

An LLM is a neural network that learned to predict the next word by reading billions of documents. It doesn't "understand" in the human sense—it's learned patterns: if it sees "The cat sat on the", it predicts "mat" is likely because that's how sentences typically complete.

The brilliant part: this simple task (predicting next words) on enough data teaches it reasoning, facts, coding, and language understanding. It's like a very smart autocomplete that can generate entire essays.

#### 2. FORMAL TECHNICAL EXPLANATION

**Definition:**
An LLM is an autoregressive transformer-based neural network that models the probability distribution over sequences of tokens:

P(text) = ∏_{i=1}^{n} P(t_i | t_1, ..., t_{i-1}; θ)

Where:
- t_i is the i-th token in the sequence
- θ are the model parameters
- The model predicts each token conditioned on all previous tokens (causal language modeling)

**Core Components:**
1. **Tokenizer**: Converts text to token IDs (subword level)
2. **Embedding Layer**: Maps tokens to dense vectors (e.g., 4096-dim for GPT-3)
3. **Transformer Blocks** (repeated L times):
   - Multi-head self-attention: learns which tokens to focus on
   - Feed-forward network: non-linear transformations
   - Layer normalization: stabilizes training
   - Residual connections: enables deep networks
4. **Output Layer**: Projects final hidden state to vocabulary logits
5. **Softmax**: Converts logits to probability distribution

**Mathematical formulation:**

Hidden state update:
h_i^l = Attention(Q_i, K, V) + FFN(h_i^{l-1})

Where Q, K, V are query, key, value matrices derived from previous layer output.

#### 3. STEP-BY-STEP WORKING

1. **Input Processing**:
   - User provides prompt: "The future of AI is"
   - Tokenizer converts to: [The, future, of, AI, is] → [1000, 2015, 45, 23, 89]

2. **Forward Pass Through Transformer**:
   - Embedding layer: each token ID → 4096-dim vector
   - Add positional encodings: absolute position information
   - Pass through L attention blocks (GPT-3 has 96 layers):
     - Each token attends to all previous tokens (causal mask)
     - Attention weights determine importance
     - Combine information across attention heads
   - Apply layer normalization and residual connections

3. **Output Prediction**:
   - Final hidden state: [h_1, h_2, h_3, h_4, h_5]
   - Take last token's representation h_5
   - Apply final linear layer + softmax
   - Get probability over 50,000 tokens: P(t_6 | context)
   - Sample or pick argmax: e.g., "revolutionary" with 28% probability

4. **Token Generation Loop**:
   - Append sampled token to sequence
   - Rerun forward pass with new sequence
   - Repeat until [END] token or max length

#### 4. DIAGRAM

```
Input: "The future of AI is"
    ↓
[Tokenizer: "The"→1000, "future"→2015, ...]
    ↓
[Embedding Layer] → Dense vectors (4096-dim each)
    ↓
[Positional Encoding] → Add position information
    ↓
[Transformer Block 1]
  ├─ Self-Attention (multiple heads)
  ├─ Feed-Forward Network
  └─ Residual Connections
    ↓
[Transformer Block 2...96]
    ↓
[Output Linear Layer + Softmax]
    ↓
[Token Probabilities: "revolutionary"(0.28), "digital"(0.15), ...]
    ↓
[Sample: "revolutionary"]
    ↓
Output: "The future of AI is revolutionary"
```

#### 5. PRACTICAL EXAMPLE

**Real production system: ChatGPT answering "Explain quantum computing"**

1. Input: "Explain quantum computing in simple terms"
2. Model runs forward pass:
   - Attention mechanism recognizes "quantum" is central
   - Previous tokens on physics and computing are relevant
   - FFN layers combine information
3. Outputs top token: "A" (probability 0.35)
4. System samples "A", now sequence is "Explain quantum computing in simple terms. A"
5. Repeat: next token might be "quantum" (probability 0.42)
6. Eventually generates: "A quantum computer uses quantum bits or qubits..."

**Key insight**: The model never "thinks" about qubits. It's pattern-matching from training data. But the patterns are so rich that it appears to reason.

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Can you explain forward pass clearly?
- Do you understand why causal masking is necessary?
- Can you connect this to practical implications (latency, cost)?

**Common mistakes:**
- Saying the model "understands" concepts (it pattern-matches)
- Not explaining autoregressive generation (why you need a loop)
- Confusing tokens with words (GPT uses subword tokens)
- Forgetting that generation is sequential (can't parallelize)

**How to stand out:**
- Mention that scaling laws follow power-law: loss ∝ N^{-α} (α ≈ 0.07)
- Explain why pretraining on next-token prediction teaches reasoning
- Discuss inference bottleneck: can only generate one token at a time
- Reference KV cache optimization: stores previous keys/values to avoid recomputation

#### 7. FOLLOW-UP QUESTIONS

1. **Autoregressive generation efficiency**: "Generating N tokens requires N forward passes. For a 4B parameter model, this is expensive. How would you speed up generation for latency-critical applications?"

2. **Causal masking necessity**: "Why do we mask future tokens during training but not during inference? What would happen if we removed causal masking?"

3. **Hallucination mechanism**: "An LLM hallucinates false facts confidently. At what point in the pipeline does this happen? Is it an attention problem, training data problem, or both?"

---

### Question 3: Inside ChatGPT: What Happens After You Hit Enter?

#### 1. INTUITIVE EXPLANATION

When you hit enter in ChatGPT:

1. Your prompt goes to OpenAI's servers
2. Your message is tokenized (converted to numbers)
3. A 175-billion-parameter neural network processes it, predicting one word at a time
4. The system streams back words as they're generated
5. A safety filter checks for harmful content
6. You see tokens appear one by one (that's why ChatGPT feels "alive"—it's not—it's just streaming)

The entire process happens in **seconds**, but it's not magic. It's billions of mathematical operations executing in parallel on specialized hardware.

#### 2. FORMAL TECHNICAL EXPLANATION

**System Architecture:**

ChatGPT-4 operates on a distributed inference pipeline:

1. **Input Layer**:
   - Text → BPE tokenizer (cl100k_base for GPT-4)
   - Adds special tokens: <|im_start|>, <|im_end|>
   - Vocabulary size: 100K tokens

2. **Model Serving Layer**:
   - Distributed across multiple GPUs/TPUs
   - Model parallelism: split layers across devices
   - Tensor parallelism: split matrices within layers
   - Uses vLLM or similar for continuous batching

3. **Inference Computation**:
   - Forward pass through transformer layers
   - KV cache: stores key-value tensors from previous tokens
   - Each new token only computes attention against cached values
   - Time-to-first-token (TTFT) latency: ~100-500ms
   - Inter-token latency: ~20-50ms

4. **Token Generation**:
   - Output logits from final layer
   - Softmax: P(t_i | context)
   - Sampling strategy: temperature, top-k, top-p
   - Token appended to context

5. **Safety & Filtering**:
   - Content policy classifier
   - Checks for PII, harmful instructions
   - Potential rejection or redaction

6. **Output Streaming**:
   - Server-Sent Events (SSE) to client
   - Streams tokens as they're generated
   - Client renders progressively in UI

**Latency Budget for a 100-token response:**
- TTFT: 200ms
- Token generation: 100 × 40ms = 4000ms
- Network overhead: 500ms
- Total: ~4.7 seconds

#### 3. STEP-BY-STEP WORKING

```
Timeline of user entering "What is AI?" and getting response:
```

**Phase 1: Request Processing (0-200ms)**
- Client sends: {prompt: "What is AI?", model: "gpt-4", temperature: 0.7}
- Arrives at load balancer (round-robin)
- Routed to available inference pod

**Phase 2: Tokenization (200-250ms)**
- BPE tokenizer: "What is AI?" → [3923, 318, 4403, 30]
- Prepend system message and conversation history
- Total input tokens: ~50

**Phase 3: Prefill (250-350ms)**
- Input tokens processed through all transformer layers simultaneously
- Attention computed over all input positions
- KV cache populated: shape [num_layers, seq_len, hidden_dim]
- Logits for last position: [1, 100K] → probability distribution

**Phase 4: Generation Loop (350-4000ms)**
- Repeat 100 times (for a 100-token response):
  1. Sample next token from logits using temperature/top-p
  2. Append to sequence: [3923, 318, 4403, 30, 7536] (added "AI")
  3. Run forward pass on NEW token only (using KV cache)
  4. Compute new logits
  5. Stream token to client via SSE
  6. Latency: ~40ms per token
- Each iteration: attention only over new token vs. cached keys/values

**Phase 5: Termination**
- Model generates [ENDOFTEXT] token
- Stop generation
- Final response sent to client

**Phase 6: Logging & Analytics**
- Log tokens, latency, user ID
- Update usage metrics
- Store for training data (potentially)

#### 4. DIAGRAM

```
User Input: "What is AI?"
    ↓
[Load Balancer] → Routes to least-loaded inference pod
    ↓
[API Gateway] → Authenticates, applies rate limits
    ↓
[Tokenizer] → [3923, 318, 4403, 30] (4 tokens)
    ↓
[Context Building] → Adds system prompt + conversation history
    ↓
[Prefill Phase] (All input tokens in parallel)
  Input: [<START>, system_prompt..., user_prompt...]
  ↓
  [Distributed Transformer Layers 1-120]
  ├─ Tensor Parallel: split across GPUs
  ├─ Pipeline Parallel: split layers across GPUs
  └─ KV Cache built: [layers, seq_len, 12800]
  ↓
  Output: Logits for next position
    ↓
[Generation Loop] (Iterative, token-by-token)
  For i = 1 to max_tokens:
    ├─ Sample token: P(t) from logits
    ├─ Stream token to client (SSE)
    ├─ Append to sequence
    ├─ Forward pass (new token only + KV cache)
    └─ Compute new logits
    ↓
[Stopping Condition]
  If t == [ENDOFTEXT] or i == max_tokens:
    → Stop generation
    ↓
[Safety Check] → Content policy classifier
  ├─ PII detection
  ├─ Harmful instruction check
  └─ Potential filtering/redaction
    ↓
[Response Finalization]
  Final response streamed to client
    ↓
[Logging] → Usage, latency, tokens logged
```

#### 5. PRACTICAL EXAMPLE

**Real scenario: User asks ChatGPT "Explain photosynthesis in 2 sentences"**

```
Timeline (actual latency):
T=0ms:     Client hits enter
T=50ms:    Request reaches OpenAI API
T=100ms:   Request queued in batch
T=250ms:   Prefill phase starts
           All 15 input tokens processed in parallel
           Takes 100ms on A100 GPU cluster
T=350ms:   Generation starts
           First token: "P" (probability 0.82)
           Streamed to client → client renders "P"
T=390ms:   Second token: "hot" (probability 0.35)
           Rendered: "Phot"
T=430ms:   Third token: "osyn" (probability 0.78)
           Rendered: "Photosyn"
...
T=1200ms:  Final token: "." [ENDOFTEXT]
           Client receives full: "Photosynthesis converts light energy into chemical energy (ATP/glucose) in plants. This process occurs in chloroplasts and is essential for life on Earth."

Total latency: 1.2 seconds for ~30 token response
```

**Why it feels instant**: Streaming makes it feel real-time, even though each token takes 40ms.

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand distributed serving architecture?
- Can you explain KV cache optimization?
- Do you know latency bottlenecks in LLM serving?
- Can you discuss trade-offs (throughput vs. latency)?

**Common mistakes:**
- Thinking generation happens "instantly" with one forward pass (it's sequential)
- Not mentioning KV cache (the key to fast generation)
- Assuming all tokens are computed in parallel (only prefill is, generation is sequential)
- Forgetting about safety/filtering overhead

**How to stand out:**
- Mention "continuous batching": while generating tokens for request A, prefill for request B
- Explain "paged attention": KV cache memory access optimization
- Discuss "speculative decoding": guess next 5 tokens, then verify, reduces latency
- Reference real systems: vLLM, TensorRT-LLM, and their optimizations
- Mention that inference is much harder than training for large models

#### 7. FOLLOW-UP QUESTIONS

1. **KV cache memory explosion**: "For a 100-token generation from a GPT-4 with 12.8K hidden dim and 32 heads, how much memory is KV cache? If you have 1M concurrent users, how do you manage memory? What's an optimization?"

2. **Batching and latency trade-off**: "If you batch 100 requests, you get higher throughput but worse latency for individual requests. How would you design a system that balances both? What parameters control this?"

3. **Streaming vs. buffering**: "Why stream tokens one-by-one instead of generating the full response and sending it? What are the trade-offs? When would you NOT stream?"

---

### Question 4: What is the Transformer architecture and how does it work?

#### 1. INTUITIVE EXPLANATION

A transformer is a neural network design that learns relationships between words by having each word "look at" every other word in a sentence (attention). Instead of processing words sequentially (like RNNs), transformers process all words in parallel, making them fast.

The key innovation: **attention mechanism**. Imagine you're reading "The bank executive came to the river bank." Attention helps the model figure out which "bank" is which by looking at context. Each word computes how much it should "attend to" every other word.

Transformers are fast to train (parallel processing), they scale well (shown to work with billions of parameters), and they capture long-range dependencies (no vanishing gradient problem like RNNs).

#### 2. FORMAL TECHNICAL EXPLANATION

**Architecture Overview:**

The transformer consists of:
1. **Input embedding + positional encoding**
2. **Stack of encoder blocks** (multi-head attention + feed-forward)
3. **Stack of decoder blocks** (similar, but causal masking)
4. **Output projection**

**Multi-Head Attention:**

For each attention head:
```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Where:
- Q (query), K (key), V (value): linear projections of input
- d_k: dimension of keys (typically d_model / num_heads)
- √d_k: scaling factor (prevents attention weights from getting too small)

Multi-head attention concatenates h attention heads:
```
MultiHeadAttention = Concat(head_1, ..., head_h) W^O
```

Where W^O is output projection.

**Feed-Forward Network:**
```
FFN(x) = max(0, xW_1 + b_1) W_2 + b_2
```

Applies two linear transformations with ReLU in between.

**Full Transformer Block:**
```
x' = LayerNorm(x + MultiHeadAttention(x))
output = LayerNorm(x' + FFN(x'))
```

Uses residual connections and layer normalization.

**Complexity:**
- Time complexity: O(n²d) where n is sequence length, d is hidden dim
- Space complexity: O(n²) for attention matrix
- This is why long sequences are expensive!

#### 3. STEP-BY-STEP WORKING

**Example: Processing "cat sat mat"**

1. **Tokenization & Embedding**:
   - "cat" → ID 150 → embedding vector (768-dim)
   - "sat" → ID 2015 → embedding vector
   - "mat" → ID 405 → embedding vector
   - Input shape: [3, 768]

2. **Positional Encoding**:
   - Position 0: add PE(0) to "cat" embedding
   - Position 1: add PE(1) to "sat" embedding
   - Position 2: add PE(2) to "mat" embedding
   - This tells model the order of words

   PE(pos, 2i) = sin(pos / 10000^(2i/d))
   PE(pos, 2i+1) = cos(pos / 10000^(2i/d))

3. **First Attention Head Computation**:
   - Q = input × W_q (768 → 64 dim for head)
   - K = input × W_k (768 → 64 dim)
   - V = input × W_v (768 → 64 dim)
   
   For "sat", attention to all words:
   - scores = [Q_sat · K_cat / √64, Q_sat · K_sat / √64, Q_sat · K_mat / √64]
   - = [0.5, 2.3, 1.2] (example values)
   - weights = softmax([0.5, 2.3, 1.2]) = [0.1, 0.6, 0.3]
   - output_sat = 0.1 × V_cat + 0.6 × V_sat + 0.3 × V_mat
   
   (Same process for all 8 heads in parallel)

4. **Concatenate Heads**:
   - Concat 8 head outputs: [64, 64, 64, ...] → 512-dim
   - Apply output projection: 512 → 768
   - Result: [3, 768]

5. **Add & Normalize**:
   - Residual: output + input = [3, 768]
   - Layer norm: normalize across feature dimension

6. **Feed-Forward Network**:
   - Linear: 768 → 3072 (expand)
   - ReLU activation
   - Linear: 3072 → 768 (project back)
   - Result: [3, 768]

7. **Residual & Norm Again**:
   - output + ffn = [3, 768]
   - Layer norm

8. **Stack More Blocks**:
   - Repeat steps 3-7 for 12 blocks (BERT) or 96 blocks (GPT-3)
   - Each block refines representations
   - Deeper blocks capture higher-level semantics

#### 4. DIAGRAM

```
Sequence: "cat sat mat"
    ↓
[Embedding + Positional Encoding]
    ├─ Embedding: [cat, sat, mat] as 768-dim vectors
    └─ Positional PE: add position info
    ↓
[Transformer Block] (repeat 12-96 times)
    ├─ Multi-Head Attention (8-12 heads)
    │   ├─ Q = input × W_q
    │   ├─ K = input × W_k
    │   ├─ V = input × W_v
    │   ├─ Attention = softmax(QK^T / √d_k) V
    │   └─ Concat 8 outputs + project
    │
    ├─ Residual Connection: output + input
    ├─ Layer Normalization
    │
    ├─ Feed-Forward Network
    │   ├─ Linear: 768 → 3072
    │   ├─ ReLU
    │   └─ Linear: 3072 → 768
    │
    ├─ Residual Connection: output + input
    └─ Layer Normalization
    ↓
[Output Projection to Vocabulary]
    ↓
[Softmax over 50K tokens]
    ↓
Predicted next token distribution
```

#### 5. PRACTICAL EXAMPLE

**Real scenario: Sentiment analysis with BERT transformer**

Input: "The movie was amazing and entertaining."

1. Tokens: ["[CLS]", "The", "movie", "was", "amazing", "and", "entertaining", "[SEP]"]

2. Attention patterns learned during pretraining:
   - "amazing" attends heavily to "The movie" (entity)
   - "was" attends to "movie" (linking)
   - [CLS] attends to all words (aggregate information)

3. After 12 layers:
   - [CLS] embedding now contains aggregate sentiment information
   - Feed to classification head: [CLS] → logits → softmax
   - Output: [0.05, 0.95] → Positive sentiment (95% confidence)

**Why it works:**
- Attention learned that "amazing" and "entertaining" are positive indicators
- Multi-head attention captures different relationships (syntax, semantics, sentiment)
- Deep stacking captures hierarchical patterns

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Can you explain attention from first principles?
- Do you understand why transformers are better than RNNs?
- Can you discuss scaling properties and limitations?

**Common mistakes:**
- Not explaining WHY scaling helps (parallel processing, attention over full context)
- Confusing positional encoding with positional embedding (PE is sinusoidal, not learned)
- Saying transformers don't have recurrence (they don't, which is GOOD—it's why they're fast)
- Not mentioning the O(n²) complexity problem for long sequences

**How to stand out:**
- Explain that transformers can capture long-range dependencies (full attention), unlike RNNs
- Mention Flash Attention: modern optimization that reduces memory from O(n²d) to O(n²)
- Discuss architectural variants:
  - Encoder-only (BERT): good for understanding
  - Decoder-only (GPT): good for generation
  - Encoder-decoder (T5): good for seq2seq tasks
- Reference the original paper: "Attention Is All You Need" (Vaswani et al.)

#### 7. FOLLOW-UP QUESTIONS

1. **Attention complexity and scaling**: "Attention is O(n²d) complexity. For a 4K context window, that's 16M operations just for attention. How do you handle 128K context windows (Gemini)? What are the trade-offs?"

2. **Positional encoding necessity**: "Why use sinusoidal positional encodings instead of learned embeddings? What property of sinusoids makes them better? What happens if you remove positional encodings entirely?"

3. **Causal vs. bidirectional attention**: "BERT uses bidirectional attention, GPT uses causal. Why would you use causal for language generation but bidirectional for understanding?"

