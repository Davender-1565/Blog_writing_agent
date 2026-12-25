# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A LangGraph "blog writing agent" that turns a topic into a Markdown blog post. All code lives in Jupyter notebooks. There is no package, test suite, linter or git repo. The three notebooks are successive versions of the same pipeline, and each one is self-contained:

- `bwa_basic.ipynb`: orchestrator → parallel workers → reducer.
- `bwa_improved_prompt.ipynb`: the same graph with stricter prompts and a richer `Task`/`Plan` schema.
- `bwa_research.ipynb` (current): adds a router and Tavily web research ahead of planning.

Generated posts are written to the working directory as `<blog_title>.md`, for example `self-attention_from_scratch_...md`.

## Environment and running

- The virtualenv is `bwa_env/` (Python 3.15, Windows), and its Jupyter kernel is `python3`. Run Python as `bwa_env/Scripts/python.exe`. Install dependencies with `bwa_env/Scripts/python.exe -m pip install -r requirements.txt`.
- `.env` provides `NVIDIA_API_KEY` and `TAVILY_API_KEY`. Never print its values.
- To run headless: `bwa_env/Scripts/jupyter.exe nbconvert --to notebook --execute --inplace bwa_research.ipynb`. The last code cell calls `run("<topic>")`, so change the topic there. Each run makes real NVIDIA and Tavily API calls.
- To read notebook code without Jupyter, load the `.ipynb` JSON and join each cell's `source`. Edit notebooks with NotebookEdit, not with shell string manipulation.
- The project sits under OneDrive. If you use `uv`, set `UV_LINK_MODE=copy` to avoid hardlink errors.

## Architecture (`bwa_research.ipynb`)

`StateGraph(State)` flow: `START → router → (research?) → orchestrator → fanout(Send) → worker ×N → reducer → END`

- **router**: uses `with_structured_output(RouterDecision)` to choose a mode (`closed_book`, `hybrid` or `open_book`) and, when research is needed, a list of search queries.
- **research**: runs `TavilySearchResults` for each query, has the LLM condense the results into an `EvidencePack`, then deduplicates by URL.
- **orchestrator**: uses `with_structured_output(Plan)` to produce 5–9 `Task`s, each with a goal, bullets, target_words and the `requires_research`/`requires_citations`/`requires_code` flags.
- **fanout**: sends one `Send("worker", payload)` per task. Each payload holds serialized dicts (`model_dump()`), which the worker rebuilds into pydantic models.
- **worker**: writes one `## Section` in Markdown. It may cite only the evidence URLs it was given.
- **reducer**: `State.sections` is `Annotated[list[(task_id, md)], operator.add]`, so parallel workers append to it. The reducer sorts by task_id, joins the sections, adds the H1 title and writes the file.

Mode semantics (open_book means news_roundup and requires citations) are enforced only through the prompt strings `ROUTER_SYSTEM`, `ORCH_SYSTEM` and `WORKER_SYSTEM`. When you change behavior, keep those three prompts consistent with each other.

## LLM gotchas

- The LLM is `ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", max_tokens=8192)`. Nemotron is a reasoning model. With thinking on, it can spend the whole `max_tokens` budget on hidden reasoning and return empty content, which shows up as missing sections in the output .md. `bwa_improved_prompt.ipynb` fixes this in the worker with `llm.with_thinking_mode(enabled=False)`. `bwa_research.ipynb` does **not** have that fix yet, so port it if sections come back empty.
- Before you recommend a replacement NVIDIA model, check that it is currently available, either by listing models or sending a test call. Models get retired.
- `requirements.txt` includes checkpointers (sqlite/postgres) and HuggingFace embeddings that the notebooks do not use yet.

## Known issue

- `bwa_research.ipynb`, cell 1: `Task.title` is typed `strn` (a typo for `str`), so the class still defines but raises `PydanticUserError: Task is not fully defined` the first time it is used, which happens in the orchestrator and worker nodes.
