# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A LangGraph "blog writing agent" that turns a topic into a Markdown blog post, with optional web research and generated images. The pipeline exists twice: in the Jupyter notebook `bwa_research_and_image_generation.ipynb`, and as `bwa_backend.py`, which the Streamlit app `bwa_frontend.py` imports. When you change one, change the other. The only intended difference is that the backend passes an as-of date to the prompts. In both, `structured_call()` also writes the JSON schema into the prompt. Keep the schema there: with `response_format` alone, Nemotron often outputs endless blank space until `max_tokens` runs out. There is no package, test suite or linter. The git repo's `main` branch tracks `origin` (GitHub). Earlier versions of the notebook (`bwa_basic`, `bwa_improved_prompt`, `bwa_research`) were removed and are available in the git history.

Generated posts are written to the working directory as `<blog_title>.md`, and images to `images/`. Characters that Windows forbids in file names are replaced with `-`; keep that, because a `:` in a file name leaves an empty-looking file.

## Environment and running

- The virtualenv is `bwa_env/` (Python 3.15, Windows), and its Jupyter kernel is `python3`. Run Python as `bwa_env/Scripts/python.exe`. Install dependencies with `bwa_env/Scripts/python.exe -m pip install -r requirements.txt`.
- `.env` provides `NVIDIA_API_KEY`, `TAVILY_API_KEY` and `GOOGLE_API_KEY`. Never print its values. The notebook reads them with `os.getenv` and does not load `.env` itself, so outside VS Code they must already be in the environment.
- To run the app: `bwa_env/Scripts/python.exe -m streamlit run bwa_frontend.py`, from the project folder, because posts and `images/` are read from and written to the working directory. The backend loads `.env` itself. The frontend must run the graph once only (`stream`, without a second `invoke`).
- To run the notebook headless: `bwa_env/Scripts/jupyter.exe nbconvert --to notebook --execute --inplace bwa_research_and_image_generation.ipynb`. The last non-empty code cell calls `run("<topic>")`, so change the topic there. Each run makes real NVIDIA, Tavily and Gemini API calls.
- To read notebook code without Jupyter, load the `.ipynb` JSON and join each cell's `source`. Edit notebooks with NotebookEdit, not with shell string manipulation.
- The project sits under OneDrive. If you use `uv`, set `UV_LINK_MODE=copy` to avoid hardlink errors.

## Architecture

`StateGraph(State)` flow: `START → router → (research?) → orchestrator → fanout(Send) → worker ×N → reducer (subgraph) → END`

- **router**: uses `structured_call(RouterDecision, ...)` to choose a mode (`closed_book`, `hybrid` or `open_book`) and, when research is needed, a list of search queries.
- **research**: runs `TavilySearchResults` for each query, has the LLM condense the results into an `EvidencePack`, then deduplicates by URL.
- **orchestrator**: uses `structured_call(Plan, ...)` to produce 5–9 `Task`s, each with a goal, bullets, target_words and the `requires_research`/`requires_citations`/`requires_code` flags.
- **fanout**: sends one `Send("worker", payload)` per task. Each payload holds serialized dicts (`model_dump()`), which the worker rebuilds into pydantic models.
- **worker**: writes one `## Section` in Markdown. It may cite only the evidence URLs it was given.
- **reducer**: a subgraph, `merge_content → decide_images → generate_and_place_images`. `State.sections` is `Annotated[list[(task_id, md)], operator.add]`, so parallel workers append to it.
  - `merge_content` sorts sections by task_id, joins them and adds the H1 title.
  - `decide_images` asks the LLM for up to 3 `ImageSpec`s, each with a `section_id`. Python then adds an `[[IMAGE_n]]` marker at the end of that section. Never ask the LLM to return the blog text: it once returned a one-line summary, which replaced the whole post.
  - `generate_and_place_images` calls Gemini, saves PNGs to `images/`, replaces the markers and writes the post. If an image fails, it leaves an `[IMAGE GENERATION FAILED]` block containing the error. An existing file with the same name is reused, even if it came from another post.

Mode semantics (open_book means news_roundup and requires citations) are enforced only through the prompt strings `ROUTER_SYSTEM`, `ORCH_SYSTEM` and `WORKER_SYSTEM`. When you change behavior, keep those three prompts consistent with each other.

## LLM gotchas

- The LLM is `ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b", max_tokens=8192)`. Nemotron is a reasoning model. With thinking on, it can spend the whole timeout or `max_tokens` budget on hidden reasoning and return nothing. The worker and `structured_call()` both use `llm.with_thinking_mode(enabled=False)` and raise `ValueError` on empty or invalid output rather than failing silently. Keep both of those in any new LLM call.
- For structured output, use `structured_call(schema, messages)`, not `llm.with_structured_output()`. The latter hides the real failure and reports a misleading 400 error about `guided_json`.
- Gemini image models have a free-tier quota of 0 (checked December 2026), so images fail with a 429 error unless the `GOOGLE_API_KEY` project has billing enabled.
- Before you recommend a replacement NVIDIA model, check that it is currently available, either by listing models or sending a test call. Models get retired.
- `requirements.txt` includes checkpointers (sqlite/postgres) and HuggingFace embeddings that the notebook does not use yet.
