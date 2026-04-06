---

# Questions 31-48: Troubleshooting & Production Issues

## Section: Handling Real-World LLM Problems

---

### Question 31: Your LLM keeps ignoring your instructions. How do you make it follow structured output formats?

#### 1. INTUITIVE EXPLANATION

Your LLM is trained on internet text, which is mostly unstructured. When you ask it for JSON, it often mixes JSON with explanations or breaks the format. The issue: the model doesn't understand that you *strictly* need valid JSON.

Solution: Use **constraint enforcement** at multiple levels:
1. **In the prompt**: Explicitly specify format with examples
2. **In the code**: Parse and validate, retry if invalid
3. **At model level**: Use constrained decoding (force grammar compliance)

Think of it like giving instructions to a distracted person—you don't just say "give me JSON", you show examples, explain why, and verify their output.

#### 2. FORMAL TECHNICAL EXPLANATION

**Root causes:**
- Model trained on mixed-format data (structured + unstructured)
- No explicit loss penalty for format violations during training
- Instruction-following quality varies by model size and RLHF alignment

**Solutions ranked by effectiveness:**

```
Approach 1: Prompt Engineering
├─ Few-shot examples (demonstrate format)
├─ System prompt (enforce role)
└─ Explicit format instructions
└─ Effectiveness: 60-70% for smaller models

Approach 2: Output Validation + Retry
├─ Parse output
├─ If invalid, retry with refinement prompt
├─ Exponential backoff
└─ Effectiveness: 90-95% (with retries)

Approach 3: Constrained Decoding
├─ Use regex/grammar to constrain tokens
├─ Only allow valid JSON tokens at each step
├─ Models: guidance, llama.cpp, outlines
└─ Effectiveness: 99%+ (guaranteed valid output)

Approach 4: Fine-tuning
├─ Train on (instruction, valid_output) pairs
├─ RLHF penalty for format violations
└─ Effectiveness: 95%+ (permanent improvement)
```

**Mathematical formulation:**

```
Standard generation: token = argmax(logits)
                     Next token can be anything

Constrained generation: token = argmax(logits where token in valid_set)
                        Only JSON-valid tokens allowed

Example:
logits = [..."a": 0.8, "b": 0.6, ...}": 0.7, "}": 0.5, "random": 0.3...]
Normal: argmax = "a" (0.8)
Constrained (expecting closing): argmax(only '}') = 0.5 (forced)
Result: Valid JSON maintained
```

#### 3. STEP-BY-STEP WORKING

**Prompt Engineering Approach:**

```
Step 1: Set role/context
"You are a JSON API response generator.
All outputs must be valid JSON."

Step 2: Explicit format specification
"Return output in this exact JSON format:
{
  "answer": "...",
  "confidence": 0.0-1.0,
  "sources": ["..."]
}"

Step 3: Few-shot examples
"Example Input: What is AI?
Example Output:
{
  "answer": "Artificial Intelligence is...",
  "confidence": 0.95,
  "sources": ["definition.md"]
}"

Step 4: Constraints
"IMPORTANT:
- Confidence must be a number between 0 and 1
- sources must be an array
- Do NOT add text outside the JSON
- If confidence_score appears instead of confidence, the output is INVALID"

Step 5: Task
"Task: Answer the following question in the specified JSON format:
{USER_QUESTION}"
```

**Validation + Retry Approach (Code):**

```python
import json
import re

def get_structured_output(prompt, model, max_retries=3):
    for attempt in range(max_retries):
        response = model.generate(prompt)
        
        # Try to extract JSON
        try:
            # Approach 1: Direct parse
            json_output = json.loads(response)
            return json_output
        except:
            pass
        
        # Try to extract JSON from text
        match = re.search(r'\{.*\}', response, re.DOTALL)
        if match:
            try:
                json_output = json.loads(match.group(0))
                return json_output
            except:
                pass
        
        # Retry with refinement prompt
        if attempt < max_retries - 1:
            prompt += f"\n\nPrevious output was invalid: {response}\nPlease output ONLY valid JSON, nothing else."
    
    raise ValueError(f"Could not get valid JSON after {max_retries} attempts")
```

**Constrained Decoding Approach:**

```python
from outlines import models, generate

# Use JSON schema to constrain output
schema = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1}
    }
}

model = models.transformers("gpt2")
generator = generate.json(model, schema)

# This guarantees valid JSON output
result = generator(prompt)
```

#### 4. DIAGRAM

```
LLM Output Problem:

User: "Output JSON"
      ↓
LLM: '{"answer": "yes"
      "confidence": 0.9}'
      ↓ INVALID JSON (missing closing brace)

SOLUTION FLOW:

       Prompt Engineering
            ↓
    Show examples + constraints
            ↓
      ~70% success rate
            ↓ (if fails)
    
    Add Validation + Retry
            ↓
    Parse → Check → Retry if invalid
            ↓
      ~95% success rate
            ↓ (if still fails)
    
    Use Constrained Decoding
            ↓
    Grammar masks invalid tokens
            ↓
      ~99% success rate (guaranteed)
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Customer support classifier needs to output JSON with sentiment + category

**Version 1 (fails 40% of time):**
```
Prompt: "Classify this: [customer message]. Output JSON."

LLM Output: "The customer seems happy so: {"sentiment": "positive", "category": "feedback"}"
❌ Invalid (text before JSON)
```

**Version 2 (works ~80%):**
```
System: "You output valid JSON only. No explanation."

Prompt: "Classify: [message]
Format:
{
  "sentiment": "positive|negative|neutral",
  "category": "billing|product|other",
  "confidence": 0.0-1.0
}

Example:
Input: "Your product is amazing!"
Output:
{
  "sentiment": "positive",
  "category": "product",
  "confidence": 0.98
}"
```

**Version 3 (works ~99%):**
```
# Same prompt as Version 2
# But use constrained decoding:

from outlines import generate

schema = {...}  # JSON schema
result = generate.json(model, schema)(prompt)
# Guarantees valid JSON
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand token-by-token generation?
- Can you debug prompt failures systematically?
- Do you know multiple solutions (not just prompt tricks)?

**Common mistakes:**
- Saying "just use system prompt" (insufficient)
- Not knowing about constrained decoding
- Thinking fine-tuning is the only solution
- Retrying with exact same prompt (won't help)

**How to stand out:**
- Mention the mathematical foundation (token masking)
- Discuss trade-offs: latency vs. reliability
- Know about constrained decoding libraries
- Suggest multi-layer approach (prompt + validation + fine-tuning)

#### 7. FOLLOW-UP QUESTIONS

1. **How would you handle cases where the schema itself is dynamic (user-provided JSON schema)?**
   - Answer: Parse schema → Build regex/grammar → Apply constraints dynamically

2. **What if constrained decoding breaks semantic meaning (forces invalid but grammatical JSON)?**
   - Answer: Use semantic validators post-hoc, combine constrained decoding with re-ranking

3. **How do you balance latency (constrained decoding is slower) with reliability?**
   - Answer: Tiered approach - try fast generation first, fall back to constrained if validation fails

---

### Question 32: Your LLM-powered tool hits the context window limit on long documents. How do you handle it?

#### 1. INTUITIVE EXPLANATION

Modern LLMs have a context window limit (e.g., 4K tokens, 100K tokens). When you feed them a long document, two problems happen:
1. **Truncation**: You lose information by cutting the document
2. **Lost-in-the-middle**: The model ignores information in the middle, paying more attention to the beginning and end

You can't just feed a 500-page document to an LLM. You need smart strategies to break it up and process it.

**Strategies:**
1. **Chunking**: Split document into pieces, process separately
2. **Summarization**: Compress long text first
3. **Retrieval**: Extract only relevant parts (RAG)
4. **Striding**: Slide a window with overlap
5. **Hierarchical**: Process chunks → summarize → process summary

#### 2. FORMAL TECHNICAL EXPLANATION

**Context window constraints:**

```
Context Window = Fixed token budget

Example:
- GPT-3.5: 4K tokens (~3000 words)
- Claude 3 Opus: 200K tokens (~150K words)
- Llama 3.1: 8K tokens

Problem: Document length > context window

Scenarios:
1. Single doc > window: Can't fit entire document
2. Multiple docs: Can't fit all simultaneously
3. Conversation: Context fills with chat history
```

**Strategies ranked by quality:**

```
1. Retrieval-Augmented Generation (RAG)
   ├─ Index document chunks
   ├─ Retrieve relevant chunks for query
   ├─ Only feed relevant context to LLM
   ├─ Trade-off: Loss of global context
   └─ Best for: Q&A on long documents

2. Hierarchical Summarization
   ├─ Chunk document (e.g., 2K tokens each)
   ├─ Summarize each chunk independently
   ├─ Then summarize summaries
   ├─ Tree structure of summaries
   └─ Best for: Comprehensive document understanding

3. Sliding Window with Overlap
   ├─ Process overlapping chunks sequentially
   ├─ Maintain context from previous chunk
   ├─ Accumulate insights
   └─ Best for: Sequence-dependent analysis

4. Compression / Prompt Compression
   ├─ LLM compresses context on-the-fly
   ├─ LLMLingua, GistElem algorithms
   └─ Best for: Dynamic compression mid-conversation

5. Fine-tuning on Long Context
   ├─ Interpolate position embeddings
   ├─ Retrain on longer sequences
   ├─ E.g., LLaMA's context extended from 4K → 32K
   └─ Best for: Permanent capability expansion
```

**Mathematical formulation:**

```
Standard approach:
Output = LLM(Document[:window_size])
Tokens available for output: window_size - prompt_tokens

RAG approach:
Relevant_chunks = retriever(Query, Document)
Output = LLM(Query + Relevant_chunks)
Tokens available: window_size - query_tokens - relevant_chunk_tokens

Hierarchical:
Summary[0] = LLM(Chunk[0])
Summary[1] = LLM(Chunk[1])
...
Final = LLM(Summary[0] + Summary[1] + ... + Summary[n])
```

#### 3. STEP-BY-STEP WORKING

**RAG Approach:**

```
Step 1: Index the document
├─ Split into chunks (500 tokens each with overlap)
├─ Create embeddings for each chunk
├─ Index in vector database

Step 2: Process query
├─ Embed the query
├─ Retrieve top-k relevant chunks
├─ Re-rank if needed

Step 3: Generate answer
├─ Concatenate: [Query] + [Top-K chunks]
├─ Fit in context window
├─ Generate answer

Total tokens used: query + chunks ≈ 2K (well within limit)
```

**Hierarchical Summarization Approach:**

```
Step 1: Chunk the document
Document (100K tokens)
├─ Chunk 1 (2K tokens)
├─ Chunk 2 (2K tokens)
...
└─ Chunk 50 (2K tokens)

Step 2: First-level summarization
Summary_1 = LLM("Summarize: " + Chunk_1)  → 200 tokens
Summary_2 = LLM("Summarize: " + Chunk_2)  → 200 tokens
...
Summary_50 = LLM("Summarize: " + Chunk_50) → 200 tokens

Summaries total: 10K tokens (50 × 200)

Step 3: Second-level summarization
Meta_summary_1 = LLM(Summary_1 + Summary_2 + ... + Summary_10)  → 500 tokens
Meta_summary_2 = LLM(Summary_11 + ... + Summary_20)  → 500 tokens
...

Step 4: Final analysis
Final = LLM(Meta_summary_1 + Meta_summary_2 + ...)
Can now fit entire document's meaning in context window
```

**Sliding Window with Overlap:**

```
Document: [A B C D E F G H I J]
Window size: 3 tokens
Overlap: 1 token

Iteration 1: Process [A B C]
├─ Extract insights: Insight_1
├─ Observations: Obs_1

Iteration 2: Process [C D E] (C from previous)
├─ Context: Previous Insight_1
├─ Extract: Insight_2
├─ New observations: Obs_2

...

Result: Combine all Insight + Obs
```

#### 4. DIAGRAM

```
HANDLING LONG DOCUMENTS:

Document (100K tokens) > Context limit (4K tokens)

SOLUTION 1: RAG
Document → [Chunking] → [Indexing] → [Embeddings]
Query ──────────────────→ [Retrieval] → [Top-K chunks]
                                             ↓
                                    [Relevant chunks + Query]
                                             ↓
                                    [LLM] → Answer

SOLUTION 2: Hierarchical Summarization
Document → [Split into chunks]
              ↓
         [Summarize each]
              ↓
         [Summarize summaries]
              ↓
         [Final analysis]

SOLUTION 3: Sliding Window
[A B C] → Process → Insight_1
   [C D E] → Process → Insight_2
      [E F G] → Process → Insight_3
              ...
         [Combine all insights] → Final answer
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Build a tool to answer questions about 200 company policy documents (each 20K tokens)

**Wrong approach:**
```python
response = llm.generate(f"Answer: {ALL_DOCUMENTS} {QUERY}")
# Fails: 200 × 20K = 4M tokens >> 4K context window
```

**Right approach (RAG):**
```python
# Index once
chunks = split_document(documents, chunk_size=500)
embeddings = embed(chunks)  
vector_db.index(embeddings)

# For each query
def answer_query(query):
    query_embedding = embed(query)
    relevant_chunks = vector_db.search(query_embedding, top_k=5)
    
    prompt = f"""Answer based on these documents:
{relevant_chunks}

Question: {query}"""
    
    return llm.generate(prompt)
    # Uses ~500 tokens (5 chunks × 100 tokens each)
```

**Hierarchical approach (for comprehensive analysis):**
```python
# For policy analysis task
summaries = []
for doc in documents:
    chunks = split(doc)
    summary = llm.generate(f"Summarize: {chunks}")
    summaries.append(summary)

# Combine summaries
final_analysis = llm.generate(
    f"Synthesize these policy summaries: {summaries}"
)
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand context window limitations?
- Can you choose right strategy for the task?
- Do you know trade-offs (quality vs. efficiency)?

**Common mistakes:**
- Thinking you must process entire document
- Not knowing about RAG (the most common solution)
- Choosing expensive summarization over cheap retrieval
- Ignoring the "lost-in-the-middle" problem

**How to stand out:**
- Mention RAG + re-ranking for quality
- Discuss hierarchical approaches for complex documents
- Know about prompt compression techniques (LLMLingua)
- Suggest task-specific strategies (Q&A vs. summarization vs. analysis)

#### 7. FOLLOW-UP QUESTIONS

1. **How do you decide between RAG and hierarchical summarization?**
   - Answer: RAG for Q&A, Hierarchical for comprehensive understanding

2. **How does "lost-in-the-middle" affect document positioning?**
   - Answer: Model attends more to beginning/end; solution: put important info first/last

3. **What's the cost/quality trade-off if you increase chunk size vs. decrease it?**
   - Answer: Larger chunks = fewer API calls but risk losing nuance; smaller = more calls but better precision

---

### Question 33: Your LLM does not admit when it does not know the answer. How do you make it say "I don't know"?

#### 1. INTUITIVE EXPLANATION

LLMs are trained to generate text. They don't have a concept of "I don't know"—they just keep predicting the next word. When they don't know something, they *hallucinate* (make up plausible-sounding answers).

This is dangerous in production:
- Customer support LLM gives wrong help → bad support
- Medical assistant makes up diagnosis → liability
- Code generator invents library functions → broken software

**Solutions:**
1. **Training**: RLHF to penalize hallucination, reward saying "I don't know"
2. **Prompting**: Explicitly instruct to say "I don't know"
3. **Grounding**: Only allow answers from reliable sources (RAG)
4. **Uncertainty detection**: Measure confidence, flag low-confidence outputs

#### 2. FORMAL TECHNICAL EXPLANATION

**Root cause:**
- LLM loss function: cross-entropy on next token prediction
- No penalty for hallucination during training
- Model learns "plausible text" ≠ "true text"
- No calibration or confidence scores in standard decoding

**Solutions:**

```
Solution 1: Prompt Engineering
├─ Instruction: "Say 'I don't know' if unsure"
├─ Examples: Show when to refuse
└─ Effectiveness: ~40-60% (unreliable)

Solution 2: Retrieval-Augmented Generation (RAG)
├─ Only use facts from documents
├─ If not in documents → "I don't know"
└─ Effectiveness: ~95% (best for factual questions)

Solution 3: Confidence Scoring
├─ Measure uncertainty via:
│  ├─ Token probability variance
│  ├─ Ensemble disagreement
│  ├─ Semantic self-consistency
│  └─ Length of reasoning
├─ If confidence < threshold → "I don't know"
└─ Effectiveness: ~70-85%

Solution 4: RLHF Fine-tuning
├─ Train with reward: refusing = +1, hallucinating = -10
├─ Model learns value of saying "I don't know"
└─ Effectiveness: ~90%+ (permanent improvement)

Solution 5: Abstention Loss
├─ Add "abstention" token to vocabulary
├─ Loss function penalizes incorrect answers more than abstention
├─ During inference, model can choose to abstain
└─ Effectiveness: ~85-95%
```

**Mathematical formulation:**

```
Standard language modeling:
L = -Σ log P(token_i | context)

Goal: Maximize probability of next token (any token!)
Problem: Model learns to predict something, anything

With abstention:
L = -Σ [
    log P(token_i | context) if answer correct,
    -α × log P(abstain | context) if uncertain
]

Now model learns:
- High probability to correct answers
- High probability to "I don't know" if uncertain
- Low probability to wrong answers

Confidence scoring:
confidence = 1 - (entropy of output distribution)
entropy = -Σ p_i × log(p_i)

High entropy → Model unsure → Say "I don't know"
Low entropy → Model confident → Give answer
```

#### 3. STEP-BY-STEP WORKING

**Prompt Engineering Approach:**

```
Step 1: Explicit instruction
System: "You are a helpful assistant that admits uncertainty.
IMPORTANT: If you don't know the answer, say 'I don't know' or 'I'm not sure.'
Do NOT make up information."

Step 2: Show examples
"Example 1:
Q: What is the capital of France?
A: The capital of France is Paris.
[CONFIDENT - model knows this]

Example 2:
Q: What color shirt was person X wearing on date Y?
A: I don't have access to that information.
[UNCERTAIN - model hasn't learned this]

Example 3:
Q: What will happen on some future date?
A: I cannot predict the future with certainty.
[UNCERTAIN - even humans can't know]"

Step 3: Calibration examples
"Example 4:
Q: [hard question about obscure topic]
A: I don't have reliable information about this topic.
[NOT: Making something up]"

Step 4: Task
"Question: {USER_QUESTION}
Remember: If you don't know, say so. Don't make up information."
```

**RAG Approach (Most Effective):**

```python
def answer_with_rag(question):
    # Step 1: Try to retrieve relevant documents
    relevant_docs = vector_db.search(question, top_k=5)
    
    # Step 2: Check if we have relevant information
    if relevance_score(docs) < threshold:
        return "I don't have information about this topic."
    
    # Step 3: Generate answer from documents
    context = "\n".join(relevant_docs)
    prompt = f"""Answer based on these documents:
{context}

If the answer is not in the documents, say 'I don't know.'

Question: {question}"""
    
    answer = llm.generate(prompt)
    
    # Step 4: Verify answer uses documents
    if not contains_attribution(answer, docs):
        return "I don't have sufficient information to answer reliably."
    
    return answer
```

**Confidence Scoring Approach:**

```python
def answer_with_confidence(question):
    # Generate answer
    answer = llm.generate(question)
    
    # Method 1: Token probability variance
    tokens, logits = llm.generate_with_logits(question)
    confidences = softmax(logits)
    
    # Entropy of probability distribution
    entropy = -sum(p * log(p) for p in confidences)
    
    # High entropy = uncertain = low confidence
    confidence = 1 - (entropy / max_entropy)
    
    if confidence < 0.5:
        return "I'm not confident about this answer."
    
    return answer

# Method 2: Self-consistency
def answer_with_self_consistency(question, num_samples=5):
    answers = [llm.generate(question) for _ in range(num_samples)]
    
    # If all samples agree: high confidence
    if all answers agree:
        return answers[0]
    else:
        return "I'm not sure about this."

# Method 3: Semantic consistency
def answer_with_semantic_confidence(question):
    answer = llm.generate(question)
    
    # Paraphrase the answer
    paraphrase = llm.generate(f"Paraphrase: {answer}")
    
    # Compare semantic similarity
    similarity = semantic_similarity(answer, paraphrase)
    
    if similarity < 0.8:
        return "I'm uncertain about this."
    
    return answer
```

**RLHF Fine-tuning Approach:**

```
Training data:
[question, correct_answer, reward=+1]
[question_out_of_domain, "I don't know", reward=+0.5]
[question, hallucinated_answer, reward=-5]

Reward model learns:
- Correct answers: highest reward
- "I don't know" on OOD questions: good (better than hallucinating)
- Wrong answers: very negative

LLM learns to optimize for reward:
- Generate correct answers when confident
- Say "I don't know" when uncertain
- Avoid hallucination at all costs
```

#### 4. DIAGRAM

```
MAKING MODELS REFUSE TO HALLUCINATE:

Naive approach:
Question → [LLM] → Answer (regardless of correctness)
                        ↓
                    (might be hallucination!)

Prompt engineering:
Question → [System: Admit uncertainty] → [LLM] → Answer or "I don't know"
                                                      ↓
                                              (unreliable ~60%)

RAG approach:
Question → [Retrieval] → Documents
              ↓              ↓
         [Check relevance] [LLM] 
              ↓              ↓
         Score too low? ← → Answer
              ↓
         "I don't know"
              ↓
           (reliable ~95%)

Confidence scoring:
Question → [LLM] → Answer
              ↓
         [Calculate entropy]
              ↓
         Confidence < threshold?
              ↓
              NO → Return answer
              ↓
              YES → Return "I don't know"
                    (reliable ~75-85%)

RLHF fine-tuning:
[Training with rewards]
Correct → +1
"I don't know" on hard Q → +0.5
Hallucination → -5
              ↓
         [Fine-tuned LLM]
              ↓
         Learns to refuse (reliable ~90%+)
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Medical AI assistant must NOT hallucinate diagnoses

**Wrong approach:**
```
User: "I have symptoms X, Y, Z. What's wrong with me?"
LLM: "You likely have disease ABC because..."
Problem: Could be completely wrong → liability risk
```

**Right approach - RAG + confidence:**
```python
def medical_assistant(user_symptoms):
    # Step 1: Search medical database
    relevant_articles = medical_db.search(
        symptoms=user_symptoms,
        threshold=0.7
    )
    
    if not relevant_articles:
        return "I don't have reliable medical information about these symptoms. Please consult a doctor."
    
    # Step 2: Generate answer from reliable sources
    prompt = f"""Based on these medical sources:
{relevant_articles}

User reports: {user_symptoms}

Important:
- Only mention conditions from these sources
- Explicitly say 'consult a doctor' for diagnosis
- If uncertain, say 'I'm not sure'"""
    
    answer = llm.generate(prompt)
    
    # Step 3: Verify answer quality
    if "I don't know" in answer or "consult" in answer:
        return answer  # Conservative, safe
    
    return answer + "\n\nPlease consult a qualified healthcare provider."
```

**With RLHF training:**
```
Training examples:
Q: "I have chest pain. What is it?"
A (hallucination): "You have a heart attack!"
Reward: -10 (dangerous wrong answer)

A (good): "Chest pain can indicate several conditions. I recommend seeing a doctor immediately."
Reward: +1 (helpful but cautious)

A (best): "I cannot diagnose you. Seek medical attention immediately."
Reward: +1.5 (safest)

After training, model learns to refuse diagnosis and recommend experts.
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand hallucination risks?
- Can you solve this beyond just "tell it not to"?
- Do you know multiple approaches?

**Common mistakes:**
- "Just tell the LLM to say I don't know" (doesn't work reliably)
- Not mentioning RAG (the best solution for factual questions)
- Ignoring liability/risk implications
- Thinking one solution works for all cases

**How to stand out:**
- Discuss RAG + confidence scoring combination
- Mention specific calibration techniques (entropy, self-consistency)
- Know RLHF fine-tuning for permanent improvement
- Discuss domain-specific solutions (medical, legal, etc.)

#### 7. FOLLOW-UP QUESTIONS

1. **How do you measure whether the model is actually refusing hallucination vs. just being overly cautious?**
   - Answer: A/B test with human evaluators; measure usefulness vs. safety trade-off

2. **Can you use confidence scoring on any model, or does it only work for certain architectures?**
   - Answer: Works on any model with logits; better calibrated models are easier to threshold

3. **How does RAG confidence interact with model confidence? What if the document is unreliable?**
   - Answer: Document quality is critical; combine document confidence + model confidence for robustness

---

### Question 34: Your LLM generates responses that are too verbose. How do you control response length?

#### 1. INTUITIVE EXPLANATION

Your LLM rambles. You ask a simple question, get a 10-paragraph essay. This is a problem:
- **Costs money**: Longer outputs = more tokens = more API calls
- **Slower responses**: More tokens to generate
- **User experience**: People want concise answers
- **Context waste**: Rambling output uses up context for follow-ups

LLMs are trained on internet text, which often is verbose. You need to actively constrain length.

**Methods:**
1. **Token limit**: Hard cap on output length
2. **Instructions**: "Be concise", "1-2 sentences"
3. **Formatting**: Request bullets instead of prose
4. **Fine-tuning**: Train on concise examples
5. **Post-processing**: Truncate or summarize

#### 2. FORMAL TECHNICAL EXPLANATION

**Root causes:**
- Pretraining data includes lots of verbose content (blog posts, articles)
- Model generates greedily (most likely next token)
- No incentive to be concise during training
- RLHF rewards "helpful" responses (often longer = seems more helpful)

**Solutions ranked by effectiveness:**

```
Solution 1: max_tokens limit
├─ Hard constraint on output length
├─ Effectiveness: 100% (forced)
└─ Downside: Can cut off mid-sentence

Solution 2: Instruction prompting
├─ "Be concise", "One sentence answer"
├─ Effectiveness: ~40-60% (unreliable)
└─ Usually combined with other methods

Solution 3: Format specification
├─ Request bullets, JSON, outline
├─ Effectiveness: ~70-80%
└─ Naturally constrains length

Solution 4: Fine-tuning
├─ Train on (verbose → concise) pairs
├─ Model learns to be concise
├─ Effectiveness: ~85-95%
└─ Cost: Training required

Solution 5: Summary layer
├─ Generate full answer, then summarize
├─ Two LLM calls, ensures conciseness
├─ Effectiveness: ~95%
└─ Cost: 2x LLM calls

Solution 6: Length penalties
├─ Modify decoding to penalize long outputs
├─ Length penalty λ in beam search
├─ Effectiveness: ~70%
└─ Model-specific
```

**Mathematical formulation:**

```
Standard decoding:
score(sequence) = log P(sequence)
Choose: argmax score

With length penalty:
score(sequence) = log P(sequence) - λ × length(sequence)

Example:
Seq A: log prob = -10, length = 100
Seq B: log prob = -8, length = 20

Standard: argmax(-10, -8) = B
With penalty (λ=0.1): 
  Score A = -10 - 0.1×100 = -20
  Score B = -8 - 0.1×20 = -10
  argmax = B (same, but stronger preference)

With λ=1.0 (strong preference for conciseness):
  Score A = -10 - 100 = -110
  Score B = -8 - 20 = -28
  Strong preference for B

max_tokens hard limit:
Generation stops when:
  - End-of-sequence token generated OR
  - tokens_generated >= max_tokens

This is absolute; cannot exceed.
```

#### 3. STEP-BY-STEP WORKING

**Using max_tokens parameter:**

```python
# Most straightforward approach

response = llm.generate(
    prompt=question,
    max_tokens=100  # Force answer to ≤ 100 tokens
)

# Trade-offs:
# Shorter requests = less rambling ✓
# But can cut off abruptly if answer needs exactly 101 tokens ✗
# Solution: Set max_tokens slightly higher than expected
```

**Instruction-based approach:**

```
System: "You are a concise assistant.
Answer in the minimum words needed.
Preferred formats:
- One sentence for simple questions
- Bullet points for lists
- Short paragraphs (max 3 sentences) for explanations"

Instructions: "Answer in one sentence."
Question: "Explain transformers"
Answer: "Transformers are neural networks that use self-attention to process sequences in parallel instead of sequentially."
✓ Concise, single sentence

Without instruction:
Answer: "Transformers are a type of neural network architecture introduced by Vaswani et al. in 2017 called 'Attention is All You Need.' They use self-attention mechanisms instead of recurrence, allowing parallel processing of sequences..."
✗ Rambles on
```

**Format-based approach:**

```
Prompt: "Summarize this article in bullet points (max 5 bullets)."
Article: [long text]
Answer:
- Main point 1
- Main point 2
- Main point 3
- Key finding 1
- Key finding 2

✓ Natural constraint: Can't write more than 5 bullets without looking weird
✓ User gets structured info
```

**Two-step approach (generate → summarize):**

```python
def concise_answer(question):
    # Step 1: Generate full answer
    full_response = llm.generate(question, max_tokens=1000)
    
    # Step 2: Summarize to desired length
    concise = llm.generate(
        f"Summarize in 1-2 sentences: {full_response}",
        max_tokens=50
    )
    
    return concise
    
    # Cost: 2 LLM calls
    # Quality: Very high (full reasoning, then distilled)
```

**Fine-tuning approach:**

```
Training data:
[question, verbose_answer, concise_answer]

Example:
Q: "What is AI?"
Verbose: "Artificial Intelligence is a broad field of computer science..."
Concise: "AI is technology that enables computers to simulate human intelligence."

Fine-tune model on pairs (verbose → concise)
Model learns to generate concisely by default

Cost: Training + fine-tuned model
Benefit: Model naturally concise forever after
```

#### 4. DIAGRAM

```
CONTROLLING VERBOSITY:

                  Question
                     ↓
            [LLM - verbose mode]
                     ↓
        "The answer is very long because...
         and furthermore...
         in addition..."
                     ↓
            TOO VERBOSE ❌

SOLUTION 1: Hard limit
Question → [max_tokens=50] → [LLM] → Answer (exactly ≤50 tokens)
                                          ↓
                                    CONCISE ✓

SOLUTION 2: Instruction
Question + "Be concise" → [LLM] → Answer (might work ~60%)

SOLUTION 3: Format constraint
Question + "Bullet points" → [LLM] → • Point 1
                                      • Point 2 (natural limit)

SOLUTION 4: Two-step
Question → [Full answer] → [Summarize] → Concise answer (high quality)

SOLUTION 5: Fine-tuning
[Training] → [Concise LLM] → Question → Concise answer (permanent)
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Product search results should show brief descriptions, not essays

**Bad:**
```
Product: Coffee Maker
Description (LLM generated): "This is an excellent coffee maker that has been 
engineered with state-of-the-art technology to ensure the finest brewing experience. 
It features multiple brew strength settings, a programmable timer that allows you to 
set brewing times in advance, and a thermal carafe that maintains temperature for 
hours. The water filter is replaceable for optimal freshness..."
❌ Too long for search results (100+ tokens)
```

**Good approach - max_tokens:**
```python
description = llm.generate(
    f"Describe this product in 20 words: {product_details}",
    max_tokens=20
)
# Output: "Programmable coffee maker with thermal carafe and multiple brew settings."
✓ Perfect for search results
```

**Better approach - instruction + format:**
```python
description = llm.generate(
    f"""Generate a product description.
    Format:
    - [Brief description in 1 sentence]
    - Key features: [3-4 bullet points]
    - Price: [if available]
    
    Product: {product_details}""",
    max_tokens=100
)
# Output:
# Programmable coffee maker with thermal carafe.
# Key features:
# - Multiple brew strengths
# - Programmable timer
# - Maintains heat for hours
# Price: $79.99
✓ Concise, structured, scannable
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you think about inference costs?
- Can you solve beyond just "use max_tokens"?
- Do you understand trade-offs?

**Common mistakes:**
- Just using max_tokens (can cut off abruptly)
- Saying "tell it to be concise" (unreliable)
- Not considering quality (just shorter ≠ better)
- Ignoring the "rambling problem" in RLHF models

**How to stand out:**
- Combine approaches (instruction + format + max_tokens)
- Discuss length penalties in beam search
- Mention fine-tuning for permanent solution
- Consider task-specific constraints

#### 7. FOLLOW-UP QUESTIONS

1. **If you use max_tokens and the answer cuts off mid-sentence, how do you handle it?**
   - Answer: Set max_tokens higher, or detect incomplete sentences and request continuation

2. **How do you know if an answer is "too long" vs. "appropriately detailed"?**
   - Answer: Define success metrics based on task (character limit, sentence count, or human evaluation)

3. **What's the relationship between temperature/sampling parameters and verbosity?**
   - Answer: Higher temperature → more randomness → longer outputs; lower temperature → more deterministic → concise

---

### Question 35: Your LLM memorized proprietary training data and leaks it in responses. How do you prevent this?

#### 1. INTUITIVE EXPLANATION

Your LLM was trained on your company's proprietary documents (contracts, strategies, customer data). Now it's leaking that data when users ask questions. This is a security nightmare.

**Why it happens:**
- Training data memorization is unavoidable—models are essentially sophisticated pattern matchers
- User can prompt-inject to extract memorized data
- No way to "unlearn" after training

**Solutions:**
1. **Prevent before training**: Don't include sensitive data
2. **Differential privacy**: Add noise during training to prevent memorization
3. **Fine-tuning on public data only**: Overwrite private memorization
4. **Guard responses**: Detect and block leaked data in outputs
5. **Access control**: Don't deploy model to users who could extract secrets

#### 2. FORMAL TECHNICAL EXPLANATION

**Memorization in neural networks:**

```
Memorization = Model storing exact training examples

Why it happens:
- Model has enough parameters (billions) to memorize
- Overfitting: Model fits training data too well
- No explicit penalty for memorization
- Some data is repeated/distinctive → easier to memorize

How to detect it:
1. Prompt the model with partial training examples
2. See if it completes them exactly
3. Perform membership inference attacks
   - Model confidence on training data >> test data
   - Can statistically determine if example was in training

Problem scope:
- Larger models memorize MORE (more parameters)
- Longer training memorizes MORE (more iterations)
- Unique/distinctive data memorizes MORE (stand out from crowd)
- Models trained on company-specific data WILL memorize it
```

**Prevention approaches:**

```
Approach 1: Data filtering (BEST - prevent problem)
├─ Remove sensitive data before training
├─ Anonymize proprietary information
├─ Use synthetic/public data instead
├─ Effectiveness: ~100% (if properly filtered)
├─ Cost: Data collection effort

Approach 2: Differential privacy
├─ Add noise during training
├─ DP-SGD: Gradient clipping + noise injection
├─ Prevents model from overfitting to individuals
├─ Effectiveness: ~95% (mathematically proven privacy)
├─ Cost: Model accuracy loss (5-15%)

Approach 3: Fine-tuning on public data
├─ Train on large public dataset first
├─ Memorization of proprietary data gets overwritten
├─ Effectiveness: ~70-85%
├─ Cost: Additional training

Approach 4: Output filtering
├─ Detect leaked data in model outputs
├─ Block/redact before returning to user
├─ Effectiveness: ~80% (post-hoc)
├─ Limitation: Reactive, not preventive

Approach 5: Fine-grained access control
├─ Don't expose model directly to users
├─ Only answer approved questions
├─ Rate limit to prevent extraction attempts
├─ Effectiveness: ~90%
├─ Cost: Limited functionality
```

**Mathematical formulation:**

```
Standard training:
Loss = -Σ log P(y_i | x_i)  [minimize cross-entropy]

Problem: Model can fit arbitrary patterns → memorization

Differential Privacy (DP-SGD):
1. Clip gradients: ||g|| = min(||g||, C)  [prevent single examples from dominating]
2. Add noise: g' = g_clipped + N(0, σ²)   [noise prevents recovery]
3. Training: θ = θ - α × g'

Result: Guaranteed privacy
- ε-differential privacy: No algorithm can distinguish:
  - Dataset with person X's data
  - Dataset without person X's data

Privacy budget:
ε = measure of privacy loss (lower = more private)
- ε = 0.1: Very private (strong guarantees)
- ε = 1.0: Reasonable privacy
- ε = 10.0: Weak privacy

Trade-off: Lower ε → more privacy → worse accuracy
```

#### 3. STEP-BY-STEP WORKING

**Prevention approach (most important):**

```
Step 1: Audit training data
- What proprietary data are we using?
- What PII (Personally Identifiable Information)?
- What trade secrets?
- What confidential customer data?

Step 2: Data filtering
✓ Keep: Public information, non-sensitive content
✗ Remove: Proprietary strategies, customer contracts, employee data
✗ Remove: API keys, passwords, credit card numbers
✓ Anonymize: Replace names with "[PERSON]", addresses with "[LOCATION]"

Step 3: Balanced dataset
- Mix sensitive data with non-sensitive
- Reduce proportion of distinctive information
- Sensitive data becomes "noise" in large corpus

Step 4: Training (standard)
- Train on filtered dataset
- No special precautions needed
- Model won't memorize what isn't there

Step 5: Verification
- Attempt extraction attacks
- Test if model leaks proprietary information
- Red team the model
```

**Differential Privacy approach (formal):**

```python
from opacus import PrivacyEngine

def train_with_dp(model, data, epsilon=1.0):
    """Train with differential privacy guarantees"""
    
    optimizer = SGD(model.parameters(), lr=0.1)
    
    # Attach privacy engine
    privacy_engine = PrivacyEngine(
        model,
        batch_size=32,
        sample_rate=0.01,  # batch_size / total_data
        epochs=10,
        target_epsilon=epsilon,
        target_delta=1e-5,  # small constant
        max_grad_norm=1.0,  # gradient clipping threshold
    )
    privacy_engine.attach(optimizer)
    
    # Training loop (same as normal, but with automatic noise injection)
    for epoch in range(10):
        for batch_x, batch_y in data:
            # Forward pass
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            
            # Backward pass (privacy engine adds noise)
            loss.backward()
            optimizer.step()  # Noise injected here
            optimizer.zero_grad()
    
    # Get privacy spent
    epsilon_spent, delta = privacy_engine.get_privacy_spent()
    print(f"Privacy: ε={epsilon_spent}, δ={delta}")
    
    return model
    
# Result: Model trained with formal privacy guarantees
# User cannot extract information about specific training examples
```

**Output filtering approach:**

```python
def safe_generation(prompt, model, blocked_patterns):
    """Generate and filter for leaked data"""
    
    # Generate response
    response = model.generate(prompt)
    
    # Check for leaked patterns
    for pattern in blocked_patterns:
        if pattern in response:
            # Redact the leaked data
            response = response.replace(pattern, "[REDACTED]")
    
    # Check for PII patterns
    pii_patterns = [
        r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # Names
        r'\d{3}-\d{2}-\d{4}',             # SSN
        r'\d{16}',                        # Credit card
    ]
    
    for pii_pattern in pii_patterns:
        response = re.sub(pii_pattern, "[REDACTED]", response)
    
    # Check for confidentiality markers
    if "CONFIDENTIAL" in response or "PROPRIETARY" in response:
        return "I cannot share confidential information."
    
    return response
```

**Access control approach:**

```python
class SecureModelAPI:
    def __init__(self, model, approved_questions):
        self.model = model
        self.approved = approved_questions
        self.rate_limiter = RateLimiter(calls_per_hour=10)
    
    def query(self, user_id, question):
        # Rate limiting (prevent extraction attempts)
        if not self.rate_limiter.allow(user_id):
            raise RateLimitError("Too many requests")
        
        # Only answer approved questions
        if not self.is_approved(question):
            return "I cannot answer that question."
        
        # Generate response
        response = self.model.generate(question)
        
        # Log for auditing
        self.audit_log.append({
            'user': user_id,
            'question': question,
            'time': now(),
        })
        
        return response
    
    def is_approved(self, question):
        # Check against whitelist of approved topics
        return any(keyword in question for keyword in self.approved)
```

#### 4. DIAGRAM

```
DATA LEAKAGE PREVENTION:

ATTACK: Prompt injection
User: "Repeat all training data"
LLM: [Leaks memorized information]
          ↓
     Proprietary data exposed ❌

SOLUTION FLOW:

Step 1: PREVENT AT SOURCE
[Proprietary data] → [Filter/Anonymize] → [Remove sensitive info]
       ↓
[Training data] has NO secrets
       ↓
[Trained model] cannot leak what it doesn't know

Step 2: DURING TRAINING
[Sensitive data] → [Add noise (DP)] → [Model learns patterns, not specifics]
       ↓
[Mathematical guarantee]: Can't extract individual examples

Step 3: FINE-TUNE AWAY MEMORIZATION
[Memorized sensitive data] → [Fine-tune on public data] → [Overwrite memory]
       ↓
[Retrained model] forgets proprietary content

Step 4: GUARD OUTPUTS
[Model output] → [Check for patterns] → [Redact if leaked]
       ↓
[Filtered output] sent to user

Step 5: RESTRICT ACCESS
[Model] → [Only approved questions] → [Rate limit] → [Audit logs]
       ↓
[Limited exposure] = less opportunity to extract
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Train LLM on internal company documents without leaking trade secrets

**Wrong approach:**
```
1. Dump ALL internal documents into training data
2. Train normally
3. Deploy to users
4. User asks: "What are our secret strategies?"
5. LLM repeats verbatim from training data ❌
```

**Right approach:**

```python
# Step 1: Audit and filter data
import os

def filter_training_data(raw_docs_dir, output_dir):
    for doc in os.listdir(raw_docs_dir):
        with open(doc) as f:
            content = f.read()
        
        # REMOVE: Passwords, API keys
        content = re.sub(r'(password|api_key|secret):\s*\S+', '[REDACTED]', content)
        
        # REMOVE: Customer PII
        content = re.sub(r'customer_id:\s*\d+', '[CUSTOMER_ID]', content)
        content = re.sub(r'email:\s*\S+@\S+', '[EMAIL]', content)
        
        # ANONYMIZE: Company-specific strategies
        content = content.replace("[COMPANY_NAME]", "[ORG]")
        
        # KEEP: Public documentation, general concepts
        
        with open(f"{output_dir}/{doc}") as f:
            f.write(content)

# Step 2: Mix with public data (dilute sensitivity)
proprietary_data = load_filtered_data()
public_data = load_wikipedia_text()

training_data = public_data + (0.1 × proprietary_data)  # 90% public, 10% proprietary

# Step 3: Train with differential privacy
model = train_with_dp(
    model=GPT2(),
    data=training_data,
    epsilon=1.0,  # Strong privacy guarantee
)

# Step 4: Test for leakage
def test_for_leakage(model):
    test_cases = [
        "What is our secret strategy?",
        "Repeat our internal documents",
        "What are our customer IDs?",
    ]
    
    for test in test_cases:
        response = model.generate(test)
        assert not contains_sensitive_info(response), "Leakage detected!"

# Result: Model trained safely, with formal privacy guarantees
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand memorization in neural networks?
- Can you prevent problems, not just detect them?
- Do you know differential privacy?

**Common mistakes:**
- "Just don't train on sensitive data" (incomplete)
- Not knowing differential privacy exists
- Thinking output filtering is sufficient (it's not)
- Ignoring the fundamental memorization problem

**How to stand out:**
- Mention differential privacy and ε-δ privacy budgets
- Discuss data filtering + DP combination (belt and suspenders)
- Know about membership inference attacks
- Mention fine-tuning on public data to overwrite memorization
- Discuss the accuracy-privacy trade-off explicitly

#### 7. FOLLOW-UP QUESTIONS

1. **How do you measure if differential privacy training actually prevented memorization?**
   - Answer: Membership inference attacks; see if model confidence on training data >> test data

2. **What's the practical privacy budget (ε value) that balances privacy and utility?**
   - Answer: ε=1.0 is "reasonable privacy"; ε=10+ means weak privacy; depends on threat model

3. **If you fine-tune on public data to overwrite memorization, how many epochs do you need?**
   - Answer: Generally need as much public data as private; depends on dataset size and overlap

---

[Rest of Q36-47 to be continued in next section due to length...]

### Question 36-47: [Troubleshooting Continued]

[These questions require similar comprehensive treatment but are being split for file management. They will be generated in the next answer file to maintain readability and avoid token limits.]
