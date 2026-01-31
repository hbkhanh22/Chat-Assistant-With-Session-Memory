# Chat Assistant with Session Memory

This repository implements a small query-understanding demo that reads conversation data, keeps short-term chat history, summarizes sessions into long-term memory, detects ambiguous queries, and (when needed) asks clarifying questions.

## Setup instructions

- Prerequisites: Python 3.10+ and an OpenAI API key.
- Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate   # On Windows use: .venv\Scripts\activate
pip install -U pip
pip install pydantic tiktoken langchain-openai langchain-core
```

- Set your OpenAI API key in the environment:

```powershell
# Windows (PowerShell)
$Env:OPENAI_API_KEY = "sk-..."
# macOS / Linux
export OPENAI_API_KEY="sk-..."
```

## How to run the demo

1. Prepare or review sample conversations in the `test/` folder. The project expects `.jsonl` files there (one JSON object per line with fields `role` and `content`). Example entries are already in `test/`.
2. Run the main script:

```bash
python main.py
```

3. While running, the script will process each `.jsonl` file in `test/`, add messages to the in-memory `MemoryManager`, and call the query understanding pipeline. Outputs are appended to the `logs/` folder under subfolders named after each test file (e.g. `logs/conversation_1/query_understanding.jsonl` and `logs/conversation_1/session_summaries.jsonl`).

## High-level design

- `main.py`: orchestrator that iterates over files in `test/`, feeds messages to `MemoryManager`, and invokes the `QueryUnderstandingPipeline` for each incoming message.
- `memory_manager.py`: maintains `chat_history`, counts tokens (using `tiktoken`), and summarizes sessions into `SessionMemory` when the configured token limit is exceeded. Summaries are written to `logs/<filename>/session_summaries.jsonl`.
- `summary_schema.py`: Pydantic schemas used for LLM-structured output and system-side session memory (`SessionMemoryLLM`, `SessionMemory`, `UserProfile`, `Entity`, `Topic`).
- `ambiguity_detection.py`: uses a structured LLM prompt to decide whether a query is ambiguous and (if so) produces a rewritten query and reason.
- `clarify_question.py`: given the original/rewritten query and context, decides whether clarifying questions are needed and returns 1–3 targeted questions.
- `query_understanding.py`: coordinates ambiguity detection, context building, clarifying-question generation, logs results to `logs/<filename>/query_understanding.jsonl`.

Data flow summary: incoming message → `MemoryManager.add_message()` → token check → (optional) summarization → `QueryUnderstandingPipeline.understand_query()` → logs written to `logs/`.

## Assumptions and limitations

- The code relies on `langchain_openai.ChatOpenAI` and `langchain_core` structured-output helpers; ensure those packages and their correct versions are installed and available.
- The environment must provide `OPENAI_API_KEY`. Without a valid key (and appropriate model access), the demo will fail to call the LLM.
- Default model in `memory_manager.py` is set to `gpt-4o-mini`. Access to that model or a compatible one is required; change `MODEL_NAME` if you need a different model.
- Token counting/limits use `tiktoken` and a small `MAX_TOKEN` threshold (100) for demo purposes — tune `MAX_TOKEN` and `RETAIN_LAST_N_MESSAGES` in `memory_manager.py` for production workloads.
- The project does not currently include robust retry/error handling for network or API failures.
- The `logs/` folder is appended to; existing logs will not be overwritten. If you want a fresh run, clear the `logs/` folder first.

## Where to look in the code

- Entry point: `main.py`
- Memory & summarization: `memory_manager.py`
- Query pipeline: `query_understanding.py`
- Ambiguity detection: `ambiguity_detection.py`
- Clarifying questions: `clarify_question.py`
- Schemas: `summary_schema.py`

## Next steps / recommendations

- Add a `requirements.txt` or `pyproject.toml` to pin versions.
- Add error handling and retries for LLM calls.
- Increase `MAX_TOKEN` and adapt summarization strategy for longer sessions.

## Example `.jsonl` format

- There are 3 files `.jsonl` for testing:
  - `conversation_1.jsonl`: Summarization first, then process query understanding.
  - `conversation_2.jsonl`: Non-Ambiguous, Long Context (Summarization Only)
  - `conversation_3.jsonl`: Highly Ambiguous, Non-Ambiguous
- Each line must be a single JSON object with `role` and `content` keys. Roles used in the repo are `user` and `assistant`.
- Each line must be a single JSON object with `role` and `content` keys. Roles used in the repo are `user` and `assistant`.
- Example file: [test/conversation_1.jsonl](test/conversation_1.jsonl)

Sample lines (from `test/conversation_1.jsonl`):

```json
{"role": "user", "content": "Hi, I am working on an AI system that needs to manage long conversations efficiently."}
{"role": "assistant", "content": "That sounds interesting. Are you focusing on memory optimization, response quality, or both?"}
{"role": "user", "content": "Both actually. I want the system to remember important things without exceeding token limits."}
```

## Logs and outputs

- After running, the pipeline writes structured JSONL logs into `logs/<testfile>/`:
  - `query_understanding.jsonl` — one JSONL entry per processed message describing the pipeline's decisions (ambiguity, rewritten query, clarifying questions, etc.).
  - `session_summaries.jsonl` — appended session summary objects generated by `MemoryManager` when the token threshold is exceeded.

- If you want a clean run, remove or rename the `logs/` directory before executing the script.

## Configuration tips

- Change the model and token thresholds in `memory_manager.py`:
  - `MODEL_NAME` — model used for LLM calls (currently `gpt-4o-mini`).
  - `MAX_TOKEN` — when exceeded triggers summarization.
  - `RETAIN_LAST_N_MESSAGES` — how many recent messages are kept after summarization.

- On Windows PowerShell, run the environment activation and script like:

```bash
.venv\Scripts\Activate.ps1
python main.py
```

## Using `requirements.txt`

Install pinned dependencies with:

```bash
pip install -r requirements.txt
```
