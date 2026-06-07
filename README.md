![Agent Flow](news_agent_image.png)
# News Discovery Agent — LangGraph + LangChain

An AI-powered personalized news retrieval agent built with LangGraph and LangChain. The agent delivers real-time, credible news links tailored to each user's interests by running a structured multi-step agentic workflow.

---

## Business Problem

Traditional search tools and generic news feeds lead to information overload. Finding relevant, trustworthy content quickly is genuinely hard. This agent solves that by combining user profiling, intelligent query generation, and source validation into a single automated pipeline.

---

## Business Impact

- **Personalized news experience** — delivers real-time news tailored to individual interests
- **Time efficiency** — eliminates manual searching; instant access to relevant updates
- **Trust and transparency** — filters out low-quality and fake news sources before delivery

---

## How It Works

The agent runs a 7-step LangGraph workflow where each step is a node and state is shared across the entire pipeline via a Pydantic `CustomerState` schema.

```
User email input
      ↓
Verify email in database
      ↓
Email found? ──── NO ──→ Register user → save to SQLite
      ↓ YES
Display user interests
      ↓
Generate expanded search queries  (GPT-4o-mini, temp=0.7)
      ↓
Fetch real-time results           (DuckDuckGo DDGS)
      ↓
Filter relevant URLs              (GPT-4o-mini, temp=0)
      ↓
Validate authentic sources        (GPT-4o-mini, temp=0)
      ↓
Deliver authenticated news links to user
```

**Why LangGraph?** The email verification step creates a conditional branch — existing users go straight to news retrieval, new users are registered first and then rejoin the main flow. LangGraph handles this stateful branching cleanly with `add_conditional_edges`, while passing the shared `CustomerState` automatically through every node.

---

## Tech Stack

| Tool | Purpose |
|---|---|
| LangGraph `0.2.60` | Agentic workflow orchestration, stateful graph execution |
| LangChain `0.3.25` | LLM chaining, prompt management, SQL agent |
| GPT-4o-mini | Query generation (temp=0.7) and source validation (temp=0) |
| SQLite + SQL Agent | User database — store and retrieve customer profiles |
| DuckDuckGo (DDGS) | Real-time news search and link retrieval |
| LangSmith | Tracing, debugging, and observability for every agent run |
| Pydantic | Typed state schema (`CustomerState`) shared across all nodes |

---

## Project Structure

```
├── notebook.ipynb              # Main notebook (see HTML export)
├── customer.db                 # SQLite database (auto-created on first run)
├── config.json                 # API keys (not committed — see setup below)
└── News_Discovery_Agent.html   # Exported notebook with full outputs
```

---

## Setup

### 1. Install dependencies

```bash
pip install \
  "langchain-core>=0.3.58,<1.0.0" \
  "langchain==0.3.25" \
  "langchain-openai==0.3.35" \
  "langchain-community==0.3.24" \
  "langchain-experimental==0.3.4" \
  "langgraph==0.2.60" \
  "langgraph-prebuilt==0.1.8" \
  "openai" \
  "chromadb" \
  "ddgs"
```

### 2. Create `config.json`

```json
{
  "API_KEY": "your_openai_api_key",
  "OPENAI_API_BASE": "your_openai_base_url"
}
```

### 3. Set up LangSmith (optional but recommended)

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_langsmith_api_key"
os.environ["LANGCHAIN_PROJECT"] = "news-discovery-agent"
```

Get your LangSmith API key at [smith.langchain.com](https://smith.langchain.com)

### 4. Run the notebook

Run all cells. On first execution you will be prompted to enter your email. If you are a new user, you will also be asked for your name and interests (comma-separated).

---

## Key Design Decisions

### Two LLM temperature settings
- `llm_low` (temp=0) — used for deterministic tasks: email lookup, source validation, URL filtering. Same input always produces the same output.
- `llm_high` (temp=0.7) — used for creative query generation, producing varied and diverse search queries from user interests.

### Pydantic state schema
All data flows through a single `CustomerState` object across every node:

```python
class CustomerState(BaseModel):
    email: Optional[str]
    name: Optional[str]
    interests: Optional[str]
    email_found: bool
    customer_id: Optional[str]
    expanded_search: List[str]
    search_results: List[Dict[str, Any]]
    filtered_urls: List[Dict[str, Any]]
    credible_urls: List[Dict[str, Any]]
```

### SQL Agent for database operations
Rather than writing hardcoded SQL queries, a LangChain SQL Agent interprets natural language instructions and generates the appropriate queries dynamically — making the database layer flexible and easy to extend.

---

## LangGraph Workflow Code

```python
workflow = StateGraph(state_schema=CustomerState)

workflow.add_node("ask_email", ask_email)
workflow.add_node("check_email", check_email)
workflow.add_node("ask_and_add_details", ask_and_add_details)
workflow.add_node("show_interests", show_interests)
workflow.add_node("expand_search_queries", expand_search_queries)
workflow.add_node("get_duckduckgo_results", get_duckduckgo_results)
workflow.add_node("filter_urls", filter_urls)
workflow.add_node("analyze_news_url", analyze_news_url)
workflow.add_node("print_url", print_url)

workflow.set_entry_point("ask_email")
workflow.add_edge("ask_email", "check_email")

workflow.add_conditional_edges(
    "check_email",
    lambda result: "show_interests" if result.email_found else "ask_and_add_details"
)

workflow.add_edge("ask_and_add_details", "show_interests")
workflow.add_edge("show_interests", "expand_search_queries")
workflow.add_edge("expand_search_queries", "get_duckduckgo_results")
workflow.add_edge("get_duckduckgo_results", "filter_urls")
workflow.add_edge("filter_urls", "analyze_news_url")
workflow.add_edge("analyze_news_url", "print_url")
workflow.add_edge("print_url", END)

graph = workflow.compile()
```

---

## Example Run

```
Enter your email ID: john@example.com

✅ Email found in database.
Hello John, your interests are: cricket, finance, technology.

--- EXPAND SEARCH QUERIES ---
Generated 3 queries based on interests...

--- FETCHING NEWS ---
Retrieved 21 results from DuckDuckGo...

--- FILTERING RELEVANT URLs ---
Kept 7 relevant URLs...

--- VALIDATING SOURCES ---
Authenticated 5 credible sources...

✅ Final News Links:
1. https://www.bbc.com/sport/cricket/...
2. https://www.reuters.com/markets/...
3. https://techcrunch.com/...
```

---

## Observability with LangSmith

Once LangSmith is configured, every agent run is automatically traced. You can inspect:
- Input and output state at each node
- Exact prompts sent to GPT-4o-mini and responses received
- Token usage and cost per run
- Which branch the conditional edge took
- Which node caused an error if the run fails

---

## References

- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [LangChain documentation](https://python.langchain.com/)
- [LangSmith](https://smith.langchain.com/)
- [DuckDuckGo Search (DDGS)](https://pypi.org/project/ddgs/)
