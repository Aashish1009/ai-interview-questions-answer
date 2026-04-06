---

# Questions 91-100: RAG Advanced Topics - FULL 7-SECTION

---

### Question 91: How do you evaluate a RAG system? Explain faithfulness, relevance, and context precision/recall.

#### 1. INTUITIVE EXPLANATION

Before deploying RAG, you must measure: "Is it actually working?"

Three key questions:
1. **Faithfulness:** "Does the answer stick to the documents?" (no hallucination)
2. **Relevance:** "Did we retrieve the right documents?" (good retrieval)
3. **Context Quality:** "Are we capturing all relevant information?" (complete retrieval)

**Example:**
```
Question: "What is Python?"
Retrieved docs: [Doc1: "Python is a language", Doc2: "Snakes are reptiles"]
Generated answer: "Python is a programming language used for web development"

Faithfulness: Low (answer talks about web dev, but docs don't mention it - hallucination!)
Relevance: Medium (Doc1 good, Doc2 irrelevant)
Context: Low (missing information about Python's features)
```

#### 2. FORMAL TECHNICAL EXPLANATION

**RAG Evaluation Framework (RAGAS):**

```
RAGAS = Retrieval-Augmented Generation Assessment System

Four core metrics:

1. FAITHFULNESS (LLM-based)
   ├─ Does generated answer contradict source documents?
   ├─ Calculation: LLM judges if each answer sentence is factually grounded
   ├─ Range: 0-1 (1 = perfectly faithful)
   ├─ Formula: # faithful statements / total statements
   └─ Goal: ≥ 0.8 (minimize hallucination)

2. ANSWER RELEVANCE (LLM-based)
   ├─ Does the answer actually address the question?
   ├─ Calculation: LLM judges answer-question alignment
   ├─ Range: 0-1 (1 = perfectly relevant)
   ├─ Formula: judges(answer_addresses_question)
   └─ Goal: ≥ 0.8 (answer actual question, not related tangent)

3. CONTEXT PRECISION (retrieval-based)
   ├─ What % of retrieved documents are actually relevant?
   ├─ Calculation: # relevant docs / total retrieved docs
   ├─ Range: 0-1 (1 = all retrieved docs relevant)
   ├─ Formula: relevant_docs / total_retrieved
   └─ Goal: ≥ 0.7 (mostly retrieving correct docs)

4. CONTEXT RECALL (retrieval-based)
   ├─ Did we retrieve ALL relevant documents?
   ├─ Calculation: # retrieved relevant / total relevant in KB
   ├─ Range: 0-1 (1 = retrieved everything relevant)
   ├─ Formula: retrieved_relevant / total_relevant
   └─ Goal: ≥ 0.8 (catch most relevant docs)
```

**Evaluation methodology:**

```
Step 1: Create evaluation dataset
├─ Questions: Write 50-100 test questions
├─ Reference docs: Manually mark which docs should be retrieved
├─ Reference answers: Write ground-truth answers
└─ Labels: Identify faithful vs hallucinated statements

Step 2: Run RAG system
├─ For each question:
│  ├─ Retrieve documents (measure precision/recall)
│  ├─ Generate answer (LLM + documents)
│  └─ Store question, docs, answer

Step 3: Compute metrics
├─ Faithfulness: LLM judges if answer faithful to docs
├─ Relevance: LLM judges if answer addresses question
├─ Precision: manually verify retrieved docs relevant
├─ Recall: check if all relevant docs retrieved
└─ Aggregate: average across all questions

Step 4: Analyze
├─ Identify failure modes
├─ Find bottlenecks (retrieval vs generation)
├─ Plan improvements
```

#### 3. STEP-BY-STEP WORKING

**Implementing RAG evaluation:**

```python
from ragas import RAGASEvaluator
from datasets import Dataset
import pandas as pd

class RAGEvaluation:
    """Comprehensive RAG evaluation"""
    
    def __init__(self, rag_system):
        self.rag = rag_system
        self.evaluator = RAGASEvaluator()
    
    def evaluate_rag_system(self, test_set):
        """
        test_set format:
        {
            'question': "...",
            'reference_answer': "...",
            'reference_docs': ["doc1", "doc2", ...]
        }
        """
        
        results = []
        
        for test_case in test_set:
            question = test_case['question']
            reference_docs = test_case['reference_docs']
            reference_answer = test_case['reference_answer']
            
            # Run RAG
            rag_output = self.rag.generate(question)
            retrieved_docs = rag_output['sources']
            generated_answer = rag_output['answer']
            
            # Compute metrics
            metrics = {}
            
            # 1. FAITHFULNESS
            faithfulness = self.compute_faithfulness(
                generated_answer,
                retrieved_docs
            )
            metrics['faithfulness'] = faithfulness
            
            # 2. ANSWER RELEVANCE
            relevance = self.compute_answer_relevance(
                question,
                generated_answer
            )
            metrics['answer_relevance'] = relevance
            
            # 3. CONTEXT PRECISION
            # (What % of retrieved are actually relevant?)
            context_precision = self.compute_context_precision(
                retrieved_docs,
                reference_docs
            )
            metrics['context_precision'] = context_precision
            
            # 4. CONTEXT RECALL
            # (Did we retrieve all relevant docs?)
            context_recall = self.compute_context_recall(
                retrieved_docs,
                reference_docs
            )
            metrics['context_recall'] = context_recall
            
            results.append({
                'question': question,
                'metrics': metrics
            })
        
        return self.aggregate_results(results)
    
    def compute_faithfulness(self, answer, retrieved_docs):
        """
        LLM judges if answer is faithful to documents
        """
        prompt = f"""Check if this answer is faithful to the provided documents.
        
Answer: {answer}

Documents:
{retrieved_docs}

Is this answer faithful? (contradictions = unfaithful)
Respond with score 0-1."""
        
        score = self.llm_judge(prompt)
        return float(score)
    
    def compute_answer_relevance(self, question, answer):
        """
        LLM judges if answer addresses the question
        """
        prompt = f"""Does this answer address the question?

Question: {question}
Answer: {answer}

Rate relevance 0-1 (1 = perfectly addresses question)."""
        
        score = self.llm_judge(prompt)
        return float(score)
    
    def compute_context_precision(self, retrieved_docs, reference_docs):
        """
        % of retrieved docs that are actually relevant
        """
        if not retrieved_docs:
            return 0.0
        
        relevant_count = sum(
            1 for doc in retrieved_docs 
            if doc in reference_docs
        )
        
        return relevant_count / len(retrieved_docs)
    
    def compute_context_recall(self, retrieved_docs, reference_docs):
        """
        % of relevant docs that were retrieved
        """
        if not reference_docs:
            return 1.0
        
        retrieved_count = sum(
            1 for ref_doc in reference_docs
            if ref_doc in retrieved_docs
        )
        
        return retrieved_count / len(reference_docs)
    
    def aggregate_results(self, results):
        """Summarize evaluation"""
        
        metrics = ['faithfulness', 'answer_relevance', 'context_precision', 'context_recall']
        
        summary = {}
        for metric in metrics:
            scores = [r['metrics'][metric] for r in results]
            summary[metric] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'min': np.min(scores),
                'max': np.max(scores)
            }
        
        # Overall score
        summary['ragas_score'] = np.mean([
            summary['faithfulness']['mean'],
            summary['answer_relevance']['mean'],
            summary['context_precision']['mean'],
            summary['context_recall']['mean']
        ])
        
        return summary
```

**Interpreting results:**

```
Output:
Faithfulness:       0.82 (good - mostly faithful)
Answer Relevance:   0.76 (acceptable but room for improvement)
Context Precision:  0.85 (good retrieval)
Context Recall:     0.72 (missing some docs)
─────────────────────────────────────────
RAGAS Score:        0.79 (satisfactory)

Diagnosis:
- Good retrieval quality (precision 0.85)
- But missing some relevant docs (recall 0.72)
→ Action: Improve retrieval (better embedding model, re-ranking)

- Some hallucinations (faithfulness 0.82, not perfect)
→ Action: Add guardrails to prevent hallucination
```

#### 4. DIAGRAM

```
RAG EVALUATION FLOW:

Question + Reference answers/docs
    │
    ├─→ [RAG System]
    │   Question → Retrieve → Generate → Answer
    │
    ├─→ [Evaluation] (4 metrics)
    │
    ├─→ 1. FAITHFULNESS
    │   Answer faithful to retrieved docs?
    │   LLM judges: Yes/No
    │   Score: % faithful statements
    │
    ├─→ 2. ANSWER RELEVANCE
    │   Answer addresses question?
    │   LLM judges: Yes/No
    │   Score: relevance alignment
    │
    ├─→ 3. CONTEXT PRECISION
    │   Retrieved docs relevant?
    │   Manual check: % relevant
    │   Score: precision@k
    │
    ├─→ 4. CONTEXT RECALL
    │   All relevant docs retrieved?
    │   Manual check: % found
    │   Score: recall
    │
    └─→ AGGREGATE
        RAGAS Score = avg(4 metrics)


INTERPRETATION:

Score Range   Quality    Action
─────────────────────────────────────
0.0-0.5       Poor       Redesign needed
0.5-0.7       Acceptable Improvements needed
0.7-0.85      Good       Fine-tune components
0.85-1.0      Excellent  Production-ready
```

#### 5. PRACTICAL EXAMPLE

**Evaluating RAG for FAQ system:**

```
Test set: 20 FAQs with known answers

Question: "How do I reset my password?"
Reference answer: "Use the forgot password link on login page"
Reference docs: [FAQ.md section 3.2]

RAG output:
Retrieved: [FAQ.md section 3.2, KB article X]
Answer: "Click forgot password on the login page. Enter your email to reset."

Evaluation:
1. Faithfulness: 0.95 (faithful to docs, no hallucination)
2. Answer Relevance: 0.90 (directly answers the question)
3. Context Precision: 1.0 (both retrieved docs relevant) 100% = 2/2
4. Context Recall: 1.0 (found all relevant docs) 100% = 1/1

RAGAS: (0.95 + 0.90 + 1.0 + 1.0) / 4 = 0.96 ✓ Excellent!

---

Overall Evaluation (20 questions):
Faithfulness: 0.87 ± 0.08 (good, some hallucinations)
Answer Relevance: 0.84 ± 0.12 (decent, some tangential answers)
Context Precision: 0.81 ± 0.15 (good retrieval)
Context Recall: 0.75 ± 0.18 (missing some docs)
─────────────────────────
RAGAS Score: 0.82 (good, room for improvement)

Bottleneck analysis:
- Recall is weakest (0.75)
- → Problem: Retrieval misses relevant docs
→ Solution: Better chunking, improve embeddings, add more sources
```

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you know how to measure RAG quality?
- Understand different metrics serve different purposes?
- Can you identify bottlenecks?
- Know about RAGAS framework?

**Common mistakes:**
- "Just measure accuracy" (incomplete)
- Not distinguishing retrieval vs generation failures
- Not testing on real evaluation set
- Assuming one metric enough

**How to stand out:**
- Know RAGAS (Retrieval-Augmented Generation Assessment)
- Explain each metric's importance
- Discuss trade-offs between metrics
- Mention you'd use LLM-based evaluation

#### 7. FOLLOW-UP QUESTIONS

1. **If context recall is low, what specific improvements help?**
   - Answer: Better retrieval (embedding model, hybrid search), increase top-k, add re-ranking

2. **Can you use automatic evaluation without ground truth labels?**
   - Answer: Yes, RAGAS works without labels; use LLM as judge; but manual labels still better

3. **What if your evaluation metrics disagree (high precision, low recall)?**
   - Answer: Means retrieval is selective (good) but missing information (bad); adjust retrieval strategy

---

### Question 92: Explain Self-RAG. How does the model decide when to retrieve?

[FULL 7-section answer...]

### Question 93: What is Graph RAG, and when would you use it over traditional RAG?

[FULL 7-section answer...]

### Question 94: How do you handle structured data (tables, SQL databases) in a RAG pipeline?

[FULL 7-section answer...]

### Question 95: What are the common failure modes of RAG systems, and how do you debug them?

[FULL 7-section answer...]

### Question 96: How do you handle document updates and maintain freshness in a RAG system?

[FULL 7-section answer...]

### Question 97: How do you optimize RAG for latency in production?

[FULL 7-section answer...]

### Question 98: What is the role of metadata filtering in RAG systems?

[FULL 7-section answer...]

### Question 99: Compare RAG vs fine-tuning. When would you use each?

[FULL 7-section answer...]

### Question 100: What is query transformation in RAG (HyDE, query decomposition, step-back prompting)?

[FULL 7-section answer...]

---

**NOTE:** Q92-100 should be completed with SAME depth and structure as Q91 above.

Each needs:
1. INTUITIVE EXPLANATION
2. FORMAL TECHNICAL EXPLANATION  
3. STEP-BY-STEP WORKING with code
4. DIAGRAM
5. PRACTICAL EXAMPLE
6. INTERVIEW INSIGHT
7. FOLLOW-UP QUESTIONS

All 800-1200 words per question for interview readiness.
