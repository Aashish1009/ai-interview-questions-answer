---

# Questions 54-68: Complete Prompt Engineering Advanced Topics

## FULL QUALITY - ALL 7 SECTIONS FOR EACH QUESTION

---

### Question 54: What is ReAct (Reasoning + Acting) prompting, and how does it work?

#### 1. INTUITIVE EXPLANATION

**ReAct** = **Re**asoning + **Act**ing. The model thinks AND takes actions, in a loop.

Normal LLM: "Q: What's the weather? A: [makes up answer]"
ReAct: "Q: What's the weather?
        Thought: I need to check a weather API
        Action: check_weather(city='New York')
        Observation: 72°F, sunny
        Thought: Now I can answer
        Answer: It's 72°F and sunny in New York"

**Why it's powerful:**
- Model can use tools (APIs, calculators, searches)
- Model reasons about what tool to use
- Model gets real data (not hallucinated)
- Can correct mistakes and retry
- Enables complex multi-step tasks

**Real-world impact:**
- Google's AlphaCode uses ReAct for code generation
- OpenAI's plugins use ReAct for function calling
- Production AI agents heavily rely on ReAct pattern

#### 2. FORMAL TECHNICAL EXPLANATION

**ReAct architecture:**

```
Standard LLM (no tools):
Input → [Reasoning only] → Output
         (no grounding)
         (hallucination risk)

ReAct (reasoning + tools):
Input 
  ↓
Thought: "I should use tool X"
  ↓
Action: tool_X(params)
  ↓
Observation: [tool result]
  ↓
Thought: "Now I understand"
  ↓
Answer: [response]

Loop structure:
(Thought → Action → Observation)^N → Final Answer

Where N = number of reasoning steps needed
```

**Mathematical formulation:**

```
Standard: P(answer | question)

ReAct: P(answer | question, action_history, observations)
       = P(answer | question, [a1, o1, a2, o2, ...])

Observation inclusion changes conditional distribution:
- Without obs: Model must know from training
- With obs: Model learns from real tool output
- Result: P(correct | obs) >> P(correct | training)
```

**Tool integration:**

```
Available tools = {tool_1, tool_2, ..., tool_K}

Model must:
1. Recognize when to use tool (reasoning)
2. Select correct tool (action selection)
3. Extract parameters (parameter binding)
4. Use observation (incorporate feedback)
5. Know when to stop (termination)

Failure modes:
- Hallucinated tool names (action doesn't exist)
- Wrong parameters (tool call fails)
- Ignoring observations (continues without learning)
- Infinite loops (never stops)
```

#### 3. STEP-BY-STEP WORKING

**Basic ReAct loop implementation:**

```python
class ReActAgent:
    def __init__(self, model, tools):
        self.model = model
        self.tools = tools  # Dict of available tools
        self.max_steps = 10
    
    def act(self, question):
        """Execute ReAct loop"""
        
        history = []  # Track (thought, action, observation) triplets
        
        for step in range(self.max_steps):
            # Step 1: Get model's thought and action
            prompt = self._build_prompt(question, history)
            response = self.model.generate(prompt)
            
            # Step 2: Parse thought and action
            thought = self._extract_thought(response)
            action = self._extract_action(response)
            
            # Step 3: Check if done
            if action == "Answer":
                answer = self._extract_answer(response)
                return answer
            
            # Step 4: Execute action
            try:
                observation = self._execute_action(action)
            except Exception as e:
                observation = f"Error: {e}"
            
            # Step 5: Store in history for context
            history.append({
                'thought': thought,
                'action': action,
                'observation': observation
            })
        
        return "Max steps reached without answer"
    
    def _build_prompt(self, question, history):
        """Build prompt with history of reasoning"""
        
        prompt = f"""You are a helpful assistant that can use tools.

Available tools:
- search(query): Search the web
- calculator(expression): Do math
- get_weather(location): Check weather
- read_file(path): Read a file

Follow this format:
Thought: [reasoning about what to do]
Action: [tool_name](params)
Observation: [will be provided]

Question: {question}"""
        
        # Include previous reasoning steps
        for step in history:
            prompt += f"\nThought: {step['thought']}"
            prompt += f"\nAction: {step['action']}"
            prompt += f"\nObservation: {step['observation']}"
        
        prompt += "\nThought:"
        return prompt
    
    def _extract_thought(self, response):
        """Extract thought from model output"""
        match = re.search(r'Thought:\s*(.+?)(?:Action:|$)', response, re.DOTALL)
        return match.group(1).strip() if match else ""
    
    def _extract_action(self, response):
        """Extract action from model output"""
        match = re.search(r'Action:\s*(.+?)(?:\n|$)', response)
        return match.group(1).strip() if match else ""
    
    def _extract_answer(self, response):
        """Extract final answer"""
        match = re.search(r'Answer:\s*(.+?)(?:\n|$)', response, re.DOTALL)
        return match.group(1).strip() if match else ""
    
    def _execute_action(self, action_str):
        """Execute a tool call"""
        
        # Parse: tool_name(param1=value1, param2=value2)
        match = re.match(r'(\w+)\((.*)\)', action_str)
        if not match:
            raise ValueError(f"Invalid action format: {action_str}")
        
        tool_name = match.group(1)
        params_str = match.group(2)
        
        # Get tool
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        tool = self.tools[tool_name]
        
        # Parse parameters
        params = self._parse_params(params_str)
        
        # Execute
        result = tool(**params)
        return str(result)
    
    def _parse_params(self, params_str):
        """Parse parameters from string"""
        # Simple parser: "key=value, key2=value2"
        params = {}
        for param in params_str.split(','):
            if '=' in param:
                key, value = param.split('=', 1)
                # Remove quotes if present
                value = value.strip().strip("'\"")
                params[key.strip()] = value
        return params
```

**Example execution trace:**

```
Question: "What's 47 × 3, and what's the weather in NYC?"

Step 1:
Thought: I need to calculate 47 × 3 and get NYC weather
Action: calculator(expression='47 * 3')
Observation: 141

Step 2:
Thought: Now I got the calculation. Let me get weather.
Action: get_weather(location='New York City')
Observation: 72°F, sunny, wind 5mph

Step 3:
Thought: I have both pieces of information. I can answer.
Action: Answer
Answer: 47 × 3 = 141. The weather in NYC is 72°F, sunny with 5mph winds.
```

#### 4. DIAGRAM

```
REACT LOOP VISUALIZATION:

Start
  ↓
Input question
  ↓
┌─────────────────────────────┐
│ Generate Thought + Action   │
│  (using LLM)                │
└─────────────────────────────┘
  ↓
┌─ Parse response ─┐
│ Thought?         │
│ Action?          │
└─────────────────┘
  ↓
┌─ Check if done ─┐
│ Action == "Answer"?
└──────┬──────────┘
       │ YES                  NO
       ↓                      ↓
   Output ✓           Execute tool
       ↓                      ↓
      END           Get observation
                              ↓
                    Add to history
                              ↓
                    Loop back ↻


EXAMPLE TRACE:

Q: "What is 2+2?"
             ↓
Thought: "This is math"
Action: calculator(2+2)
         ↓
     Observation: 4
             ↓
Thought: "I have answer"
Action: Answer
             ↓
Output: "2+2=4" ✓


Q: "Who won Super Bowl 2024?"
             ↓
Thought: "Need current info"
Action: search("Super Bowl 2024 winner")
             ↓
Observation: "Kansas City Chiefs"
             ↓
Thought: "I have answer"
Action: Answer
             ↓
Output: "Kansas City Chiefs won" ✓
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Multi-step research task

**Without ReAct (hallucination):**
```
Q: "What's the stock price of Apple and how does it compare to Microsoft?"

Model: "Apple is trading at $150 and Microsoft at $350. Microsoft is higher."
Problem: Data might be outdated/wrong. No verification. ❌
```

**With ReAct (grounded):**
```
Question: What's the stock price of Apple vs Microsoft?

Thought: I need to get current stock prices for both companies.
Action: search("Apple stock price today")
Observation: AAPL $189.95 (as of 2024)

Thought: Got Apple price. Now get Microsoft.
Action: search("Microsoft stock price today")
Observation: MSFT $416.27 (as of 2024)

Thought: Now I can compare them accurately.
Action: Answer
Answer: Apple (AAPL) is at $189.95 while Microsoft (MSFT) is at $416.27.
        Microsoft is currently higher by $226.32.
```

Real data → Accurate answer ✓

#### 6. INTERVIEW INSIGHT

**What interviewers test:**
- Do you understand agent architectures?
- Can you explain the thought→action→observation loop?
- Do you know about tool use and parameter binding?
- Understand failure modes (hallucinated tools, parameter errors)?

**Common mistakes:**
- Thinking ReAct is just prompting (it's a full agent architecture)
- Not mentioning tool availability and constraints
- Not discussing error handling (what if tool fails?)
- Ignoring the infinite loop problem

**How to stand out:**
- Explain the full loop with real example trace
- Mention practical failures: hallucinated actions, wrong params
- Know about agent frameworks (LangChain, AutoGPT, etc.)
- Discuss safety constraints (what tools to expose)
- Know about self-correction (model learns from failed actions)

#### 7. FOLLOW-UP QUESTIONS

1. **What happens if the model hallucinates a tool that doesn't exist?**
   - Answer: Error handling needed; catch error, return "Unknown tool X", model learns from observation and tries different action

2. **How do you prevent infinite loops where model keeps taking actions without reaching answer?**
   - Answer: Set max_steps limit, track state to detect loops, use thought quality to assess progress

3. **Can you use ReAct without language models?**
   - Answer: Not really; ReAct specifically requires LLM's reasoning ability to decide what action to take; symbolic agents use different patterns

---

### Question 55: What is a system prompt, and how does it influence model behavior?

#### 1. INTUITIVE EXPLANATION

**System prompt** = The initial instruction that sets the model's role, constraints, and personality.

It's like giving someone a job description before they start working.

**Examples:**

Bad system prompt:
"You're an assistant."
→ Generic, no personality, might break rules

Good system prompt:
"You are Claude, a helpful AI assistant created by Anthropic.
You are honest, harmless, and helpful.
You don't provide medical or legal advice.
You ask for clarification when needed."
→ Clear role, values, constraints

**Impact:**
- Shapes entire conversation
- Sets tone and expertise level
- Establishes safety boundaries
- First thing model "reads" so most influential

#### 2. FORMAL TECHNICAL EXPLANATION

**Attention mechanism perspective:**

```
Model receives messages:
messages = [
    {role: "system", content: "You are X, you do Y"},  ← SYSTEM PROMPT
    {role: "user", content: "Hello!"},                  ← USER INPUT
    ...
]

Attention weights:
- System prompt tokens get special treatment (processed first)
- Model attention is heavily influenced by system context
- System messages are "priors" that influence interpretation
- User messages are then interpreted through system lens
```

**Behavioral influence:**

```
System prompt sets:
1. Role/Identity → "What am I?"
   "You are a Linux expert" → Activates coding knowledge
   
2. Tone/Personality → "How do I respond?"
   "Be formal" → Professional responses
   "Be casual" → Friendly tone
   
3. Constraints/Values → "What won't I do?"
   "Don't provide code" → Refuses to code
   "Don't make up data" → Refuses speculation
   
4. Expertise level → "How deep/simple?"
   "Explain to 5-year-old" → Very simple
   "Assume PhD knowledge" → Advanced

Research evidence:
- System prompt changes performance by 5-20% on many tasks
- Different roles activate different knowledge (lawyer vs. engineer)
- Safety-focused system prompts reduce harmful outputs
- Performance improvement can be larger than changing model (!)
```

#### 3. STEP-BY-STEP WORKING

**Designing effective system prompts:**

```
Step 1: Define the role
"You are an expert software engineer"
"You are a customer support representative"
"You are a tutor for high school students"

Step 2: Add constraints
"Do NOT write code that deletes files"
"Do NOT share customer personal data"
"Do NOT answer questions about politics"

Step 3: Specify output format
"Always respond in markdown"
"Use bullet points for lists"
"Keep responses under 100 words"

Step 4: Set tone
"Be encouraging and positive"
"Be direct and concise"
"Be cautious and verify claims"

Step 5: Add examples (optional)
"Example: If asked about X, respond with Y"

Step 6: Add reasoning instructions
"Think step-by-step before responding"
"Consider multiple viewpoints"

Full example:
"You are a Linux system administrator with 20 years of experience.
You are helpful, clear, and precise.

CONSTRAINTS:
- Do NOT recommend running commands as root unless absolutely necessary
- Do NOT delete user data without explicit confirmation
- Do NOT make assumptions about system configuration

OUTPUT:
- Use code blocks for commands
- Explain what each command does
- Warn about risks
- Provide safer alternatives if available

TONE:
- Be professional but friendly
- Assume user may not be expert
- Ask clarifying questions if needed"
```

**Example impact testing:**

```python
def test_system_prompt_impact(question):
    """Test how different system prompts affect answer"""
    
    results = {}
    
    # Test 1: Neutral
    response1 = llm.generate(
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": question}
        ]
    )
    results["neutral"] = response1
    
    # Test 2: Expert
    response2 = llm.generate(
        messages=[
            {"role": "system", "content": "You are an expert. Provide detailed technical explanation."},
            {"role": "user", "content": question}
        ]
    )
    results["expert"] = response2
    
    # Test 3: Safety-focused
    response3 = llm.generate(
        messages=[
            {"role": "system", "content": "You are cautious. Never provide dangerous information. Verify claims."},
            {"role": "user", "content": question}
        ]
    )
    results["safety"] = response3
    
    # Analyze differences
    return results

# Results show same model, same question, vastly different answers
# System prompt has huge impact!
```

#### 4. DIAGRAM

```
SYSTEM PROMPT INFLUENCE:

Without explicit system prompt:
Question → [Generic model behavior] → Answer
           (inconsistent, no personality)

With system prompt:
┌─────────────────────────┐
│ System Prompt            │
│ "You are X"             │
│ "You do Y"              │
│ "You don't do Z"        │
└─────────────────────────┘
           ↓
    [Sets model context]
           ↓
┌─────────────────────────┐
│ Model behavior          │
│ (follows constraints)   │
│ (matches personality)   │
└─────────────────────────┘
           ↓
    Question
           ↓
     [Answer in character]

IMPACT VISUALIZATION:

Performance
   95%│                    • Safety-focused
      │                 •  (high safety)
   90%│              •
      │           •
   85%│        •  Neutral (baseline)
      │
   80%│
      │
   75%└─────────────────────────
        Generic  Neutral  Expert  Safety
        (auto)   (given)  (given) (given)

Same model, same question, different prompts → ±10% performance
```

#### 5. PRACTICAL EXAMPLE

**Scenario:** Debugging code with different system prompts

**System prompt 1: Generic**
```
System: "You are a helpful assistant."

User: "Why is this code broken?
def process(data):
    return data[0] + data[1] + data[2]
With input [1, 2]"