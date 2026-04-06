---

### Question 5: What are the key components of the Transformer architecture?

#### 1. INTUITIVE EXPLANATION

The transformer is like a Swiss Army knife with specialized parts:
- **Embeddings**: Convert words to numbers the neural network understands
- **Positional encoding**: Tell the model WHERE in the sequence each word is
- **Attention**: Let each word pay different amounts of "attention" to other words
- **Feed-forward**: Non-linear transformations to mix information
- **Normalization & residuals**: Technical tricks to make training stable and deep

Each component solves a specific problem. Remove any one, and performance drops significantly.

#### 2. FORMAL TECHNICAL EXPLANATION

**Core Components:**

1. **Token Embedding (d_model dimensions)**
   - Maps vocabulary indices to dense vectors
   - Learnable matrix E ∈ ℝ^{|V| × d_model}
   - For GPT-3: 175B parameters implies 50K vocab × ~3200 dim

2. **Positional Encoding**
   - Sine/cosine functions: PE(pos, 2i) = sin(pos/10000^(2i/d))
   - Injective: each position has unique encoding
   - Relative position property enables relative position awareness

3. **Multi-Head Attention** (h heads, d_k = d_model/h)
   - Typically 8-12 heads
   - Each head learns different representation subspaces
   - Allows model to attend to different aspects

4. **Feed-Forward Network**
   - Two linear layers with ReLU activation
   - Inner dimension d_ff typically 4 × d_model
   - Provides non-linear mixing

5. **Layer Normalization**
   - Normalizes across feature dimension
   - Pre-norm or post-norm variants exist
   - Pre-norm is more stable for training

6. **Residual Connections**
   - Skip connections enabling very deep networks
   - Gradient flows directly through skip paths
   - Essential for training 96+ layer models

7. **Causal Masking (Decoder only)**
   - Prevents attending to future tokens during training
   - Ensures autoregressive property

8. **Scaling Factor √d_k**
   - Prevents attention weights from vanishing/exploding
   - Results in better gradient flow

#### 3. STEP-BY-STEP WORKING

Full forward pass for one transformer block processes input through:
1. Layer normalization
2. Multi-head attention with causal masking
3. Residual connection and layer norm
4. Feed-forward network
5. Final residual connection
Repeat this L times (BERT: L=12, GPT-3: L=96)

#### 4. DIAGRAM

```
Input sequence: [token_1, token_2, ..., token_n]
    ↓
[Embedding + Positional Encoding]
    ↓
[Transformer Block ×L times]
  ├─ Layer Norm
  ├─ Multi-Head Attention (8-12 heads)
  ├─ Residual + Layer Norm
  ├─ Feed-Forward Network
  └─ Residual
    ↓
[Output Projection]
    ↓
[Softmax] → Token probabilities
```

#### 5. PRACTICAL EXAMPLE

BERT processing "Apple released iPhone":
- Token 0: "Apple" learns company identity through attention to context
- Token 1: "released" learns to connect subject and object
- Token 2: "iPhone" learns product relationship
- After 12 blocks, representations encode semantic meaning

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand each component's purpose?
- Can you explain design trade-offs?
- Do you know why certain choices matter?

**Common mistakes:**
- Confusing layer norm with batch norm
- Not explaining √d_k scaling importance
- Thinking residual connections are optional
- Misunderstanding causal masking purpose

**How to stand out:**
- Mention RMSNorm (used in LLaMA)
- Discuss FFN expansion ratio trade-offs
- Explain positional encoding relative position awareness
- Reference modern variants: Flash Attention, GQA, ALiBi

#### 7. FOLLOW-UP QUESTIONS

1. "Why does pre-norm work better than post-norm? What happens to gradients?"
2. "Why 4x FFN expansion specifically? Is it optimal?"
3. "Do attention heads specialize or are they redundant?"

---

### Question 7: What is tokenization in LLMs?

#### 1. INTUITIVE EXPLANATION

Tokenization breaks text into pieces the neural network can process. Instead of processing 1M possible words, we use 50K subword tokens. This handles rare words naturally—"cryptocurrency" becomes known pieces even if never seen before.

It's like how you read unfamiliar words letter-by-letter but recognize common patterns.

#### 2. FORMAL TECHNICAL EXPLANATION

**Tokenization Pipeline:**
Text → Preprocessing → Encoding → Token IDs

**Encoding Methods:**
- **Word-level**: Simple but needs huge vocabulary (100K+)
- **Character-level**: Small vocabulary (~256) but long sequences
- **Subword-level**: SOTA balance using 50K vocabulary

**Byte Pair Encoding (BPE):**
- Start with characters
- Iteratively merge most frequent adjacent pairs
- Continue until target vocabulary size (50K)
- Result: common patterns become tokens

**Token IDs Mapping:**
- Special tokens: <|start|>=0, <|end|>=1, [PAD]=2
- Common words: "the"=262, "a"=318
- Subword continuations: "##ing"=4234

#### 3. STEP-BY-STEP WORKING

**Tokenizing "Let's tokenize this!":**

1. Raw text: "Let's tokenize this!"
2. Preprocessing: Handle contractions, whitespace
3. BPE encoding: Iteratively merge frequent pairs
4. Final tokens: ["Let", "'s", " token", "ize", " this", "!"]
5. Convert to IDs: [1638, 338, 11369, 1082, 341, 0]

#### 4. DIAGRAM

```
Input: "Transformers are revolutionary!"
    ↓
[Preprocessing]
    ↓
[BPE Encoding]
  ├─ Character split
  ├─ Merge most frequent pairs
  └─ Repeat until 50K vocab
    ↓
[Vocabulary Lookup]
    ↓
Token IDs: [2456, 892, 389, 5123, 341, 12]
```

#### 5. PRACTICAL EXAMPLE

GPT-4 tokenizing "ChatGPT is cool":
- Characters: 15
- Tokens: 4 (Chat, GPT, is, cool)
- API cost: $0.000002 (at $0.0005 per 1K tokens)
- Compression: 3.75 chars per token

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Subword tokenization vs. alternatives?
- Trade-offs (vocabulary, compression, rare words)?
- Practical implications (cost, context window)?

**Common mistakes:**
- Thinking tokenization is "split by whitespace"
- Not knowing different models use different tokenizers
- Underestimating cost/latency impact
- Confusing BPE with WordPiece

**How to stand out:**
- Mention Chinese text tokenizes 3-5x less efficiently
- Same text = different token counts across models
- Why ~50K vocabulary is optimal
- Token efficiency directly impacts API costs and context usage

#### 7. FOLLOW-UP QUESTIONS

1. "Why does Chinese text tokenize so inefficiently? How would you fix it?"
2. "What happens if you fine-tune with one tokenizer but inference uses another?"
3. "Why have special tokens like <|im_start|>? What breaks if you use regular text?"

---

### Question 8: Explain BPE (Byte Pair Encoding).

#### 1. INTUITIVE EXPLANATION

BPE is an algorithm that learns text compression by finding common patterns. It repeatedly finds the most common adjacent token pair and merges them. After 50K merges, you have a 50K token vocabulary that efficiently encodes text.

Think of it like abbreviating: "Good Morning" becomes "GM" because it appears frequently.

#### 2. FORMAL TECHNICAL EXPLANATION

**BPE Algorithm:**

```
Initialize vocab with all characters
While vocab_size < target_size (50K):
  Find most frequent adjacent pair
  Merge pair into single token
  Add to vocabulary
```

**Key Properties:**
- Frequency-based merging is near-optimal
- Greedy approach (local optimization)
- Results in ~3-4x text compression for English
- No Out-of-Vocabulary tokens (any sequence encodable)

**Encoding:**
- Once vocabulary learned, encoding is greedy
- Longest match first: find longest matching token
- Results in unique, deterministic tokenization

#### 3. STEP-BY-STEP WORKING

**Example on "aaabdaaabac":**

Iteration 0: vocab = {a, b, c, d, </w>}
Iteration 1: (a,a) appears 3 times → merge to "aa"
Iteration 2: (aa,a) appears 2 times → merge to "aaa"
Iteration 3: (aaa,b) appears 2 times → merge to "aaab"
...continue until target vocab size

Final encoding: Apply learned vocabulary in order of merges (longest first)

#### 4. DIAGRAM

```
Corpus: "hello" "world" "hello"
    ↓
Character split: h|e|l|l|o</w> w|o|r|l|d</w>
    ↓
Merge Pass 1: (e,l) appears 3 times
    ↓
h|el|l|o</w> w|o|r|l|d</w>
    ↓
Merge Pass 2: (l,o) appears 2 times
    ↓
... continue 50K times ...
    ↓
Final vocab: [<special>, 'h', 'e', 'l', 'o', 'w', 'r', 'd',
              'el', 'lo', 'hel', 'ell', 'hello</w>', ...]
```

#### 5. PRACTICAL EXAMPLE

GPT-2 BPE on "The quick brown fox jumps":
- Tokens: ["The", "quick", "brown", "fox", "jump", "s"]
- Character-level would be: T|h|e| |q|u|i|c|k|... = 25 tokens
- BPE: 6 tokens = 4x compression

Common patterns learned early:
- "ing", "ed", "ly" → frequent suffixes
- "the", "and", "or" → common words
- Rare sequences stay decomposed

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand iterative merging process?
- Why frequency-based merging works?
- Practical implications?

**Common mistakes:**
- Thinking BPE learns "words" (it learns subword tokens by frequency)
- Not understanding greedy frequency approach
- Confusing BPE with WordPiece (uses likelihood ratio, not frequency)
- Thinking vocabulary is language-universal

**How to stand out:**
- Frequency-based merging is information-theoretically near-optimal
- BPE is language-agnostic (works for any script)
- BPE slower to tokenize (greedy matching) vs. faster inference
- GPT models use modified BPE with special whitespace handling
- Mention SentencePiece as simpler alternative

#### 7. FOLLOW-UP QUESTIONS

1. "Is greedy merging optimal? Can you construct worse case?"
2. "Why special whitespace handling in GPT? What problem does it solve?"
3. "If you fine-tune GPT-2 on medical text with poor tokenization, retrain BPE?"

---

### Question 9: Explain WordPiece and SentencePiece.

#### 1. INTUITIVE EXPLANATION

**WordPiece** (used in BERT):
- Similar to BPE but uses likelihood ratio instead of frequency
- Merges pairs that increase probability of training data most
- More statistically principled than simple frequency

**SentencePiece** (used in LLaMA, T5):
- Treats text as sequence of bytes, not pre-split words
- Works directly on raw text (no whitespace preprocessing)
- Language-agnostic: works equally well for any script
- Simpler and more elegant than BPE

#### 2. FORMAL TECHNICAL EXPLANATION

**WordPiece Algorithm:**

Instead of frequency, uses likelihood ratio:
```
score(pair) = freq(pair) / (freq(a) × freq(b))
```

This measures how much merging improves language model likelihood.

Merge pairs with highest score, repeat until target vocab size.

**Properties:**
- More principled: based on language model likelihood
- Results in fewer merges for same vocab size
- Better compression for structured text
- More complex to compute than BPE

**SentencePiece:**

Unigram Language Model approach:
```
Initialize vocab with all characters
For each iteration:
  Compute loss without each token
  Remove tokens with smallest loss increase
  Continue until target vocab size
```

**Key differences from BPE:**
- Bottom-up (removes least useful) vs top-down (merges frequent)
- Works on bytes directly (no word splitting)
- Uses statistical significance, not frequency
- Language-agnostic by design

#### 3. STEP-BY-STEP WORKING

**WordPiece on "uncharacteristically":**

Initial tokens: u|n|c|h|a|r|a|c|t|e|r|i|s|t|i|c|a|l|l|y

Iteration 1:
- Count all pairs and their likelihood scores
- (c,h) appears in "ch" → high score (common digraph)
- (a,l) appears in "al" → lower score
- (t,i) appears in "ti" → score
- Merge (c,h) → "ch"

Iteration 2:
- New pairs: (u,n), (n,ch), (ch,a), ...
- Find highest scoring pair
- Merge

Continue until 30K vocab

**SentencePiece on same text:**

Start with bytes: [u, n, c, h, a, r, ...]
Calculate loss for each token in training data
Remove tokens that increase loss least
Repeat 30K times
Result: vocabulary of useful subword units

#### 4. DIAGRAM

```
WordPiece Algorithm:
Word: "uncharacteristically"
    ↓
[Character split] u|n|c|h|a|r|a|c|t|e|r|i|s|t|i|c|a|l|l|y
    ↓
[Score all pairs by likelihood ratio]
├─ (u,n): score = freq(un)/(freq(u)×freq(n))
├─ (c,h): score = freq(ch)/(freq(c)×freq(h)) ← highest
└─ ...
    ↓
[Merge highest scoring pair] → "ch"
    ↓
u|n|ch|a|r|a|c|t|e|r|i|s|t|i|c|a|l|l|y
    ↓
[Repeat until 30K vocab]

SentencePiece Algorithm:
Raw text: "uncharacteristically"
    ↓
[Initialize with bytes]
    ↓
[Calculate loss without each token]
├─ Loss without 'u': 0.23
├─ Loss without 'n': 0.15
├─ Loss without 'a': 0.89 ← most important
└─ ...
    ↓
[Remove tokens with smallest loss increase]
    ↓
[Repeat until 30K vocab]
```

#### 5. PRACTICAL EXAMPLE

**BERT (WordPiece):**
- Text: "playing"
- Tokens: ["playing"] (single token, learned in vocab)
- Same as: ["play", "##ing"] if "playing" frequency is low

**LLaMA (SentencePiece):**
- Text: "playing"
- Direct byte → tokens mapping
- Handles any script equally well (English, Chinese, etc.)
- Works on raw text without preprocessing

**Key difference in practice:**
- WordPiece: "The bank executive" → ["The", "bank", "executive"]
- SentencePiece: "The bank executive" → ["▁The", "▁bank", "▁executive"]
  (▁ marks whitespace)

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand difference from BPE?
- When to use which?
- Trade-offs between them?

**Common mistakes:**
- Thinking WordPiece and BPE are the same
- Not understanding likelihood ratio motivation
- Thinking SentencePiece needs word splitting (it doesn't!)
- Not knowing which models use which

**How to stand out:**
- Explain why likelihood ratio is better than frequency (principled)
- SentencePiece is truly language-agnostic (no script bias)
- WordPiece results in fewer vocabulary tokens for same coverage
- SentencePiece is bottom-up (removing unimportant), BPE is top-down (merging frequent)
- Modern LLMs prefer SentencePiece (LLaMA, Mistral, etc.)

#### 7. FOLLOW-UP QUESTIONS

1. "Why is likelihood ratio better than frequency for tokenization? Construct an example where they differ."
2. "SentencePiece handles any script equally. How does it avoid script-specific biases that BPE might have?"
3. "You're building a multilingual model. Would you use WordPiece or SentencePiece? Why?"

---

### Question 10: What is positional encoding, and why is it needed in Transformers?

#### 1. INTUITIVE EXPLANATION

Transformers process all words in parallel through attention, which is great for speed but terrible for understanding order. If you feed "I ate an apple" vs. "an apple ate I", the same tokens in different orders would produce identical results without positional information.

Positional encoding adds information about position. The model learns that "I" at position 0 means something different than "I" at position 3.

Without it: "the cat sat on the mat" = "mat the on sat cat the" (same tokens, different meaning)
With it: Model knows position, can distinguish proper order

#### 2. FORMAL TECHNICAL EXPLANATION

**Sinusoidal Positional Encoding:**

```
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Where:
- pos: position in sequence (0, 1, 2, ..., n-1)
- i: dimension index (0, 1, 2, ..., d_model/2)
- d_model: model dimension (768 for BERT, 4096 for GPT-3)

**Key Properties:**

1. **Periodic**: Each dimension oscillates at different frequencies
   - Dimension 0: frequency 1 Hz (period 2π)
   - Dimension 1: frequency 1/10000 Hz (period 20000π)
   - Dimension i: frequency 1/10000^(2i/d) Hz

2. **Unique**: Each position has unique encoding
   - PE(0) ≠ PE(1) ≠ PE(2) ≠ ...
   - Provably: 50000 positions can be uniquely encoded with d=512

3. **Relative position aware**: PE(pos+k) can be expressed as linear transformation of PE(pos)
   - This means attention can learn relative positions
   - Crucial for generalization to longer sequences

4. **Bounded**: All values in [-1, 1]
   - Won't explode or vanish during training
   - Safe to add to embeddings

**Alternative: Learned Positional Embeddings**
- Simple: treat position as another token, embed it
- Downside: can't generalize beyond training sequence length
- Modern models mostly use sinusoidal or relative approaches

**Modern variants:**
- **Rotary Position Embedding (RoPE)**: Rotate attention queries/keys by position angle
- **ALiBi**: Relative position bias in attention (no explicit encoding)
- **T5 Bias**: Learnable relative position biases

#### 3. STEP-BY-STEP WORKING

**Computing PE for position 2, dimension 0-3 of BERT (d_model=768):**

```
pos = 2, d_model = 768

Dimension 0 (i=0):
  PE(2, 0) = sin(2 / 10000^0) = sin(2) ≈ 0.909

Dimension 1 (i=1):
  PE(2, 1) = cos(2 / 10000^0) = cos(2) ≈ -0.416

Dimension 2 (i=2):
  PE(2, 2) = sin(2 / 10000^(2/768)) = sin(2 / 10000^0.0026) ≈ sin(2 / 10000^0) ≈ sin(2) ≈ 0.909
  
Wait, let me recalculate properly:
  i=2: exponent = 2*2/768 = 4/768 = 0.0052
  10000^0.0052 ≈ 1.000052
  PE(2, 2) = sin(2 / 1.000052) ≈ sin(1.9999) ≈ 0.9093

Dimension 3 (i=3):
  i=3: exponent = 2*3/768 = 6/768 = 0.0078
  10000^0.0078 ≈ 1.000078
  PE(2, 3) = cos(2 / 1.000078) ≈ cos(1.9999) ≈ -0.4158

Result: PE(2) = [0.909, -0.416, 0.909, -0.416, ...]
```

**At inference:** Position 1000 can be encoded (unlike learned embeddings limited to training length)

#### 4. DIAGRAM

```
Sequence: "The cat sat"
Positions: [0,   1,   2]

Position 0: PE(0)
├─ Dimension 0: sin(0/10000^0) = sin(0) = 0
├─ Dimension 1: cos(0/10000^0) = cos(0) = 1
├─ Dimension 2: sin(0/10000^(1/384)) = 0
├─ Dimension 3: cos(0/10000^(1/384)) = 1
└─ ... continues ...

Position 1: PE(1)
├─ Dimension 0: sin(1/10000^0) = sin(1) ≈ 0.841
├─ Dimension 1: cos(1/10000^0) = cos(1) ≈ 0.540
├─ Dimension 2: sin(1/10000^(1/384)) ≈ 0.841
├─ Dimension 3: cos(1/10000^(1/384)) ≈ 0.540
└─ ...

Position 2: PE(2)
├─ Dimension 0: sin(2) ≈ 0.909
├─ Dimension 1: cos(2) ≈ -0.416
├─ Dimension 2: sin(2/1.000052) ≈ 0.909
├─ Dimension 3: cos(2/1.000078) ≈ -0.416
└─ ...

Visualization:
Dim 0: sin curve (period 2π ≈ 6.28 positions)
Dim 1: cos curve (period 2π)
Dim 2: sin curve (period 2π×10000^(1/384) ≈ longer period)
Dim 3: cos curve (longer period)
...
Dim 767: very slow oscillating curve

Higher dimensions oscillate more slowly = capture longer-term patterns
```

#### 5. PRACTICAL EXAMPLE

**BERT processing "I saw the cat on the mat":**

Tokens: I(0) saw(1) the(2) cat(3) on(4) the(5) mat(6)

Without positional encoding:
- Attention: "the" at position 2 sees "the" at position 5 → identical representations
- Model can't distinguish which "the" is which
- Attention weights would treat them identically

With sinusoidal PE:
- "the" at position 2: embedding + PE(2)
- "the" at position 5: embedding + PE(5)
- Different PE values make representations distinct
- Model can learn "position 2 'the' is before noun" vs. "position 5 'the' is before preposition"

**At inference with longer sequence:**
- Training sequence: max 512 tokens
- Inference sequence: 4096 tokens
- Sinusoidal PE works fine (periodic, no upper bound)
- Learned positional embeddings would fail (outside training range)

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Why is position information necessary?
- Why sinusoidal over learned embeddings?
- Can you generalize beyond training length?

**Common mistakes:**
- Saying PE is "just adding position number" (it's sinusoidal!)
- Thinking learned embeddings work at longer sequences
- Not understanding relative position awareness property
- Confusing PE with attention masking

**How to stand out:**
- Explain the relative position property mathematically
- Mention that sinusoidal PE has been mostly replaced by RoPE in modern models
- Discuss why RoPE is better: works in complex space, learned rotation angles
- Reference ALiBi: no explicit PE, just relative position bias in attention
- Note that position encoding is crucial for length generalization

#### 7. FOLLOW-UP QUESTIONS

1. "Sinusoidal PE works for any sequence length. Prove that PE(pos+k) can be expressed as linear transformation of PE(pos)."

2. "RoPE (Rotary Position Embedding) rotates Q and K by position angle. Why is rotation better than addition?"

3. "You have a model trained on 512 tokens. You want it to handle 4096 tokens. Can you use learned PE? What about sinusoidal? RoPE?"

