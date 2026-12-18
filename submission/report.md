---
candidate_name: "Jeet Rakesh Bheriya"
github_repo: "https://github.com/jeetbheriya/FIPL-Winter-Assessment26-27.git"
llm_models: ["none"]                
embedding_model: "none"          
retrieval: "BM25 + char n-gram TF-IDF + error-code graph + RRF, top 5" 
storage: ["JSON File"]               
extensions_built: ["smarter_retrieval", "graphrag", "safety", "better_testing", "cost_speed"] 
avg_cost_usd_per_ticket: 0.0  
p95_latency_seconds: 0.012   
---

# Report

## 1. Summary
1. Basically It's a local python app with 0 mandatory third-party packages and no api key needed by default.
2. Supports 4 required commands - index, predict, evaluate, view and runs in approx 12ms p95/ticket @ $0.00 cost.
3. Optional OpenAI/gemini hook exists in solution/llm_client.py.

## 2. Architecture
1. Input JSON ticket enters solution/pipeline.py 
2. solution/safety.py strips prompt-injection / fake-role sentences while keeping safe error codes, and masks PII
3. solution/text_utils.py extracts error codes and normalizes words
4. solution/retriever.py searches index/kb_index.json
5. solution/classifier.py computes R6, R1, R2, R4, and R7.
6. solution/synthesizer.py builds verified citations + safe solution + private technical_solution
7. solution/rbac.py checks the viewer's --role, --user, and --assigned-to and hides technical_solution from everyone except the assigned developer

--> Sending raw text straight to one LLM prompt or keyword search would be slower, cost money, hallucinate ticket IDs, and risk leaking developer fixes to prompt injection. Separating retrieval, rules, sanitization, and RBAC makes it fast, deterministic, and safe.

```mermaid
flowchart LR
  A[New ticket] --> B[...]
```

## 3. How it decides
-> R1 (solvable_by_ai) — classify_solvability in solution/classifier.py:
1. Uses regex rules for non-support requests: new builds/features/integrations, staff training/workshops, multi-year data migration, license/pricing quotes, client VPN/hardware issues.
2. Has a guard so existing broken features with error codes aren't wrongly routed to manual.
3. Everything else is true.

-> R2 (clarity) — assess_clarity in solution/classifier.py:
1. Flags a ticket unclear if: very short text, vague complaints with no context, error code alone with no cause/state, or the user explicitly says info is missing.
2. Lists what's missing and fills suggested_rewrite.

-> R4 (requires_technical_team) — route_technical_team in solution/classifier.py:
1. Scores technical symptoms minus non-tech symptoms.
2. Adds KB evidence from retrieved tickets, weighting symptom similarity over error code alone so shared codes like SAL-EINV-401 still split right (T-10004 = dev, T-10017 = support).
3.  If unclear with weak tech symptoms, only escalates to dev when exact-code KB matches are exclusively developer tickets.

-> R5 (Privacy) — solution/safety.py + solution/rbac.py:
1. At index/predict time (safety.py): splits "Assigned developer only: ..." clauses out of KB solutions, removes prompt-injection lines, and scrubs hotfixes, worker/service names, and UPPER_SNAKE DB/lock/queue tokens from public solution and citation quotes.
2. At view time (rbac.py): Python if check returns technical_solution only when role == "developer" AND user is non-empty AND assigned_to is non-empty AND user == assigned_to. Ticket text is never used for permissions.

## 4. Finding the right sources
-> Indexing (solution/knowledge_base.py):
1. Reads past_tickets.json (60 tickets) — excludes practice_tickets.json.
2. Chunks the 5 module .txt files into 36 chunks so a specific small fix matches directly instead of getting diluted by the whole file.
3. Re-infers each past ticket's real module from text + error code (because portal module labels are noisy, e.g., T-10043 is tagged finance even though it's sales SAL-SAVE-502).
4. Builds a lightweight knowledge graph in JSON linking tickets ↔ error codes, modules, components, and config keys.

-> Searching (solution/retriever.py):
1. Combines 3 signals: (1) BM25 on normalized word tokens, (2) Char n-gram (3–4) TF-IDF cosine for typos/partial spellings, (3) Exact error-code graph boost.
2. Merges rankings using Reciprocal Rank Fusion, removes duplicate citation IDs, drops hits below a relevance floor (0.28), and only returns verified KB IDs.

## 5. Techniques and why
| Technique | Simpler option | Why I chose it | Evidence |
| missing-info clarity check | word-count only | write 1 short phrase in your own words | clarity_f1: 0.0 -> 1.0 |
| hybrid BM25 + char n-gram + graph + RRF | keyword search only | write 1 short phrase (typos/Hinglish/error codes) | citation_hit_rate: 1.0 (15/15) |
|symptom + exact-code dev routing|error code only|write 1 short phrase (same code can be dev or support)| technical_routing_f1: 0.8571 -> 1.0; SAL-EINV-401 (T-10004 vs T-10017)|
| Python RBAC + sanitizer + leak scrubber| LLM prompt instructions only | write 1 short phrase (code cannot be tricked by ticket text) |RBAC & injection tests pass|
|local stdlib pipeline + cache|paid LLM API on every ticket| write 1 short phrase (free, fast, runs offline)|$0.0 cost, 11.93 ms p95|

## 6. Results
| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 1.0 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0 |

1. Bullet 1: T-20016 — predicted module sales, gold is other (influenced by T-10025/T-10028). Write your fix idea (e.g., stronger out-of-scope → other rule).
2. Bullet 2: T-20018 — gold has no KB source ([]), but it cited loosely related finance tickets with confidence 0.40. Write your fix idea (e.g., higher citation cutoff score).
3. Bullet 3: T-20019 (or T-20020) — gold has no KB source ([]), yet it cited loosely related tickets with confidence 0.51 (T-20020: 0.60). Write your fix idea (e.g., require stronger match before citing).

## 7. Limitations and next steps
- Limitations: (2–3 short phrases)
 1. Only 20 evaluation tickets (1.0 could drop on harder/unseen data).
 2. Regex/rules can miss new phrasing.
 3. No vector embeddings or live LLM phrasing yet.
 4. Still returns weak citations on some no-KB-answer tickets (T-20018–T-20020).
- Next week: (2–3 short phrases)
 1. What you would build with 1 more week (pick 2–3: dense embeddings, stricter citation threshold, larger test set, optional LLM summarization/eval, MCP server).
- Assumptions: (2–3 short phrases)
 1. Defaulted to LLM_PROVIDER=none so anyone can run it without an API key.
 2. Exact string match for --user == --assigned-to developer access.
 3. Latency measured locally on Windows, Python 3.13.3.
