---

### Question 31: What is prompt engineering, and why is it critical for AI applications?

#### 1. INTUITIVE EXPLANATION

Prompt engineering is the art of asking questions that get good answers from language models.

Bad question: "Tell me about AI"
→ Generic, rambling response

Good question: "Explain transformer attention in 3 sentences. Focus on why it's better than RNNs."
→ Specific, focused, useful

Prompt engineering is critical because:
- **LLMs are sensitive to how you ask**: Small wording changes → big output changes
- **No training needed**: Can improve performance without fine-tuning (save money)
- **Fast iteration**: Change prompt, immediate results (vs. weeks of training)
- **Accessibility**: Non-ML engineers can improve performance

Before prompt engineering: LLMs seemed unreliable
After good prompts: They work surprisingly well

#### 2. FORMAL TECHNICAL EXPLANATION

**Prompt structure:**

```
Prompt = [Context] + [Task] + [Instructions] + [Examples]

Example:
You are an expert data scientist. 
[Context]

Your task is to analyze this customer feedback and classify sentiment.
[Task]

Classify as: positive, negative, or neutral.
Explain your reasoning in one sentence.
[Instructions]

Example 1:
Feedback: "This product is amazing!"
Classification: positive
Reasoning: Uses enthusiastic language "amazing"
[Examples]
```

**Key components:**

1. **System prompt** (sets context):
   - Define role: "You are a helpful assistant"
   - Set tone: "Be concise and technical"
   - Provide constraints: "Don't make up information"

2. **Task description**:
   - Clear what you want: "Classify this sentiment"
   - Not: "Tell me about this" (too vague)

3. **Instructions**:
   - Format output: "Return as JSON"
   - Reasoning: "Show your work"
   - Length: "Keep response under 100 words"

4. **Examples (few-shot)**:
   - Demonstrate expected behavior
   - More examples → better performance (usually)
   - Especially for new/complex tasks

5. **Chain-of-thought**:
   - Ask model to reason step-by-step
   - "Let's think step by step:" improves accuracy
   - Helps with complex reasoning

**Empirical findings:**

```
Task: Sentiment classification

Prompt 1 (bad):
"Classify: I love this product"
Accuracy: 80%

Prompt 2 (better):
"Classify as positive or negative: I love this product"
Accuracy: 92%

Prompt 3 (best):
"Your task is sentiment classification.
Return: {sentiment: "positive"|"negative", confidence: 0.0-1.0}
Feedback: I love this product
Reasoning: Use word 'love' as strong positive indicator"
Accuracy: 98%

Improvement: ~20% from good prompt engineering (no model change!)
```

**Scaling with prompting:**

```
Small model (7B) + great prompts ≈ Large model (70B) + ok prompts

Example:
LLaMA-7B + few-shot + CoT: 75% accuracy
GPT-3.5 + zero-shot: 76% accuracy
(Similar performance, 10x parameter difference!)
```

#### 3. STEP-BY-STEP WORKING

**Designing a prompt for classification task:**

```
Step 1: Identify your task
Goal: Classify product reviews as "helpful" or "not helpful"

Step 2: Define system context
"You are an expert at evaluating product review quality."

Step 3: Specify task clearly
"Your task is to classify whether a product review is helpful."

Step 4: Add instructions
"A helpful review:
- Provides specific details
- Is honest and balanced
- Explains why they liked/disliked it

A non-helpful review:
- Is too generic
- Contains only praise or pure criticism
- Doesn't explain reasoning"

Step 5: Add examples (few-shot)
"Example 1:
Review: 'This product is great'
Classification: Not helpful
Reason: Too generic, no specific details

Example 2:
Review: 'The coffee maker brews quickly (5 min) and keeps coffee hot for hours. Downsides: a bit loud when brewing. Overall worth the $50 price.'
Classification: Helpful
Reason: Specific details, pros and cons, clear reasoning"

Step 6: Add reasoning instruction
"Let's analyze this step-by-step:
1. Does the review provide specific details?
2. Is it balanced (pros and cons)?
3. Does it explain reasoning?

Review to classify: {USER INPUT}"

Step 7: Test and iterate
Test on 10 examples
If accuracy < 90%:
  - Add more examples
  - Clarify instructions
  - Try chain-of-thought
  - Reorder examples
```

#### 4. DIAGRAM

```
PROMPT ENGINEERING PROCESS:

                        ┌─ Bad prompt
                        │ "Tell me about AI"
                        │ Low quality output
                        ↓
Start: Need AI help → Bad output?
                        ↓
                    Improve prompt
                        ↓
Add context: "You are an expert..."
Add clarity: "Specifically focus on..."
Add examples: "Example: ..."
Add structure: "Output as JSON..."
Add reasoning: "Let's think step-by-step..."
                        ↓
                    Test on examples
                        ↓
                    Good output?
                       ↙          ↘
                     YES          NO
                      ↓            ↓
                   Done        Iterate
```

#### 5. PRACTICAL EXAMPLE

**Real prompt engineering iteration:**

Customer support chatbot

**Version 1 (bad):**
```
"You are a helpful chatbot. Answer customer questions."

Question: "Why won't my product work?"
Response: "There could be many reasons... have you tried restarting? Maybe it needs updates. It could be a hardware issue. Contact support if nothing works."
(Vague, not helpful)
```

**Version 2 (better):**
```
"You are a customer support specialist for Product X.
Answer customer questions helpfully.
If you don't know the answer, say 'I don't know, I'll escalate to support.'
Be concise but friendly."

Question: "Why won't my product work?"
Response: "I'm happy to help! Could you provide more details:
1. What specific issue are you experiencing?
2. When did it stop working?
3. What have you tried already?

In the meantime, try: restart device, check batteries, verify connections."
(Better, but still generic)
```

**Version 3 (best):**
```
"You are a customer support specialist for Product X.
Your goal: solve customer problems quickly.

If customer reports a problem:
1. Ask for specific error message or behavior
2. Suggest 3 most common fixes:
   - Restart
   - Check batteries/cables
   - Update firmware
3. If problem persists, escalate

Be concise (2-3 sentences max).
Be empathetic ('I understand...', 'That must be frustrating...')
Never make up technical details you're unsure about."

Question: "Why won't my product work?"
Response: "I understand how frustrating that is! To help quickly, could you tell me:
- What exactly is happening? (won't turn on, not responding, etc.)
- Have you restarted it?

Most common fixes: restart, check battery/cables, update firmware (Settings > System > Updates)."
(Specific, helpful, friendly)
```

**Results:**
- Version 1: 60% customer satisfaction
- Version 2: 75% customer satisfaction
- Version 3: 88% customer satisfaction

(No model change, just prompt engineering!)

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand LLM sensitivity to prompts?
- Can you design effective prompts?
- Do you know when to use prompting vs. fine-tuning?

**Common mistakes:**
- Using vague prompts and blaming the model
- Not including examples (even 2-3 help significantly)
- Overcomplicating prompts (simpler is often better)
- Treating prompt engineering as unimportant (it's critical!)

**How to stand out:**
- Explain that prompting is a learnable skill
- Discuss prompt structure systematically
- Mention few-shot learning benefits with data
- Reference that chain-of-thought improves reasoning
- Note that good prompts scale better than model size

#### 7. FOLLOW-UP QUESTIONS

1. "Design a prompt for a complex task (e.g., code review). What components would you include? How would you test effectiveness?"

2. "Few-shot prompting works well for text classification. Why does it work? Is there a limit to how many examples help?"

3. "For a task, should you prefer prompt engineering or fine-tuning? What are the trade-offs?"

---

### Question 32: Explain zero-shot, one-shot, and few-shot prompting with examples.

#### 1. INTUITIVE EXPLANATION

Three ways to get a model to do something without training:

**Zero-shot:** No examples, just ask
- "Classify this as positive or negative: 'Great product!'"
- Model uses general knowledge

**One-shot:** Show one example
- "Example: 'Great product' = positive. Classify this: 'Awful'"
- Model learns the pattern from one case

**Few-shot:** Show multiple examples (usually 3-5)
- Show 3-5 examples of correct classifications
- Model pattern-matches to your examples
- Much more reliable than zero-shot

**Analogy:**
- Zero-shot: Asking someone to drive a car without ever seeing one (relies on general knowledge)
- One-shot: Showing them one car drive (one example to learn from)
- Few-shot: Showing them multiple drives (builds confidence)

#### 2. FORMAL TECHNICAL EXPLANATION

**Zero-shot learning:**

```
Definition: Perform task without task-specific training examples

Format:
Input: [task description] + [input to classify]
Output: [prediction]

Example:
"Classify as positive or negative: 'I love this product'"
→ "positive"

Relies on: Pre-training knowledge
Accuracy: Baseline, often 70-80% for simple tasks
```

**One-shot learning:**

```
Definition: Perform task with exactly one training example

Format:
Input: [one example] + [input to classify]
Output: [prediction]

Example:
"Positive: 'I love this product'
Classify: 'I hate this product'"
→ "negative"

Relies on: Pattern matching from single example + pre-training
Accuracy: Better than zero-shot, ~75-85%
```

**Few-shot learning:**

```
Definition: Perform task with k examples (usually 2-5)

Format:
Input: [k examples] + [input to classify]
Output: [prediction]

Example:
"Examples:
'I love this product' = positive
'This is terrible' = negative
'Best purchase ever' = positive
'Waste of money' = negative

Classify: 'Pretty good overall'"
→ "positive"

Relies on: Pattern matching from multiple examples
Accuracy: Much better, ~85-95% for well-designed examples
```

**Empirical performance scaling:**

```
Task: Product review sentiment classification

Model: GPT-3

Zero-shot: 
  Accuracy: 78%
  Latency: 100ms
  Cost: $0.002 per input

One-shot:
  Accuracy: 82% (+4%)
  Latency: 105ms
  Cost: $0.003 per input

Few-shot (5 examples):
  Accuracy: 91% (+13%)
  Latency: 120ms
  Cost: $0.005 per input

Few-shot (10 examples):
  Accuracy: 93% (+15%)
  Latency: 150ms
  Cost: $0.008 per input

Trade-off: Accuracy vs. latency/cost
Few-shot sweet spot: 3-5 examples (diminishing returns after)
```

#### 3. STEP-BY-STEP WORKING

**Example task: Named Entity Recognition (NER)**

**Zero-shot approach:**

```
Prompt:
"Extract named entities from this text.
Return as JSON: {entities: [{name, type}]}.
Types: PERSON, LOCATION, ORGANIZATION.

Text: 'Apple CEO Tim Cook announced new products in San Francisco.'"

Model processes:
1. Reads task description
2. Understands NER task from general knowledge
3. Identifies entities: Apple (ORG), Tim Cook (PERSON), San Francisco (LOCATION)
4. Returns JSON

Result (success): 
{entities: [{name: 'Apple', type: 'ORGANIZATION'},
            {name: 'Tim Cook', type: 'PERSON'},
            {name: 'San Francisco', type: 'LOCATION'}]}

Result (typical accuracy): 70-75%
```

**One-shot approach:**

```
Prompt:
"Extract named entities from text.
Types: PERSON, LOCATION, ORGANIZATION.

Example:
Text: 'Steve Jobs founded Apple in Cupertino.'
Entities: {Apple: ORGANIZATION, Steve Jobs: PERSON, Cupertino: LOCATION}

Text: 'Apple CEO Tim Cook announced new products in San Francisco.'"

Model processes:
1. Sees example showing extraction pattern
2. Learns: brand names → ORGANIZATION, people names → PERSON, places → LOCATION
3. Applies pattern to new text
4. Identifies entities

Result (typical accuracy): 80-85% (+10%)
```

**Few-shot approach:**

```
Prompt:
"Extract named entities from text.
Types: PERSON, LOCATION, ORGANIZATION.

Example 1:
Text: 'Steve Jobs founded Apple in Cupertino.'
Entities: Apple=ORG, Steve Jobs=PERSON, Cupertino=LOC

Example 2:
Text: 'Microsoft CEO Satya Nadella visited New York.'
Entities: Microsoft=ORG, Satya Nadella=PERSON, New York=LOC

Example 3:
Text: 'Google co-founder Sergey Brin presented at Stanford.'
Entities: Google=ORG, Sergey Brin=PERSON, Stanford=LOC

Text: 'Apple CEO Tim Cook announced new products in San Francisco.'"

Model processes:
1. Sees 3 examples establishing clear pattern
2. Understands entity types and format
3. Highly confident in applying pattern
4. Identifies entities correctly

Result (typical accuracy): 90-95% (+15-20%)
```

#### 4. DIAGRAM

```
PERFORMANCE vs. EXAMPLES:

Accuracy
    ↑
    │
95% │      Few-shot (5 examples)
    │         ████
90% │      ████
    │     ████
85% │    ████  One-shot (1 example)
    │   ████
80% │  ████
    │ ████
75% │ █
70% │████  Zero-shot (0 examples)
    ├─────────────────────────────
    0   1   2   3   4   5   6   7  Examples

Key insight:
- Zero-shot: Uses model's pre-training knowledge
- 1-2 examples: Rapid improvement
- 3-5 examples: Good accuracy, diminishing returns
- >5 examples: Minimal improvement, increased cost/latency
```

#### 5. PRACTICAL EXAMPLE

**Real customer classification task:**

Classify customer emails into categories: "billing", "technical", "feedback", "other"

**Zero-shot:**
```
Prompt: "Classify this email into: billing, technical, feedback, other.

Email: 'I was charged twice for my subscription. Can you help?'

Classification: billing"

Accuracy tested on 100 emails: 72%
Issues: Confuses technical + billing sometimes
```

**One-shot:**
```
Prompt: "Classify email into: billing, technical, feedback, other.

Example:
Email: 'The app crashes when I upload files'
Category: technical

Email: 'I was charged twice for my subscription. Can you help?'
Classification: billing"

Accuracy: 81%
```

**Few-shot:**
```
Prompt: "Classify email into: billing, technical, feedback, other.

Examples:
Email: 'The app crashes when I upload files'
Category: technical

Email: 'I was overcharged on my invoice'
Category: billing

Email: 'Your UI design is really intuitive, great work!'
Category: feedback

Email: 'I have a question about refunds'
Category: billing

Email: 'I was charged twice for my subscription. Can you help?'
Classification: billing"

Accuracy: 93%
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Understand difference between zero/one/few shot?
- Can you choose appropriately?
- Do you know performance curves?

**Common mistakes:**
- Always using few-shot (may not be necessary)
- Thinking one-shot equals one training iteration (it's pattern matching)
- Not testing zero-shot baseline first
- Overloading examples (diminishing returns)

**How to stand out:**
- Explain that few-shot is "in-context learning" not training
- Discuss example selection: quality matters more than quantity
- Mention that order of examples can matter (demonstrate effect)
- Reference few-shot scaling laws
- Note that some tasks need zero-shot others benefit from few-shot

#### 7. FOLLOW-UP QUESTIONS

1. "If few-shot works so well, why not use 100 examples? What are the trade-offs?"

2. "Example ordering: does the order of few-shot examples matter? Design an experiment to test."

3. "For a new task, how do you decide: zero-shot, few-shot, or fine-tuning?"

(Continuing with more questions in next batch to reach Q50+...)
