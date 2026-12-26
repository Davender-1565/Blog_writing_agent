# Blog Writing Agent

An AI agent that turns a topic into a complete technical blog post in Markdown. It decides whether the topic needs web research, plans the sections, writes them in parallel, and can add generated images.

It is built with [LangGraph](https://langchain-ai.github.io/langgraph/), uses NVIDIA's Nemotron model for writing and Tavily for web search, and has a Streamlit web app.

- [Features](#features)
- [How it works](#how-it-works)
- [Getting started](#getting-started)
- [Using the app](#using-the-app)
- [Using the notebook](#using-the-notebook)
- [Project structure](#project-structure)
- [Customizing](#customizing)
- [Design notes](#design-notes)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

## Features

- **Research only when needed.** A router sends evergreen topics straight to planning, and searches the web for topics that depend on recent facts.
- **Structured planning.** Each post gets an outline of 5–9 sections, each with a goal, key points and a target word count.
- **Parallel writing.** All sections are written at the same time. A full post took about 75–100 seconds in our test runs.
- **Source links.** For research-based posts, the writer is told to cite only the web pages that were found.
- **Optional images.** The agent can plan up to three images and generate them with Gemini. This needs a paid Gemini key.
- **Web app.** Generate posts, follow progress, inspect the plan and sources, reopen past posts, and download the results.

## How it works

```mermaid
flowchart TD
    start(["Topic"]) --> router["Router: is research needed?"]
    router -->|"yes"| research["Research: search the web and pick sources"]
    router -->|"no"| orchestrator["Orchestrator: plan the sections"]
    research --> orchestrator
    orchestrator --> w1["Worker: section 1"]
    orchestrator --> w2["Worker: section 2"]
    orchestrator --> wn["Worker: section N"]
    w1 --> merge
    w2 --> merge
    wn --> merge
    subgraph reducer["Reducer"]
        merge["Merge the sections in order"] --> decide["Decide which images would help"]
        decide --> place["Generate and place the images"]
    end
    place --> done(["Markdown file"])
```

| Step | What it does |
|---|---|
| **Router** | Chooses a mode (see below) and writes search queries if research is needed |
| **Research** | Runs each query through Tavily, then condenses the results into a list of sources without duplicates |
| **Orchestrator** | Produces the plan: title, audience, tone and sections |
| **Workers** | Write one section each, in parallel |
| **Reducer** | Joins the sections in order, adds images and saves the post |

The router picks one of three modes:

| Mode | Used for | Web research |
|---|---|---|
| `closed_book` | Evergreen topics, such as "How self-attention works" | No |
| `hybrid` | Mostly evergreen topics that need current examples | Yes |
| `open_book` | News, rankings, pricing and "latest" topics | Yes, written as a news roundup |

## Getting started

### Requirements

- Python. The project was developed with Python 3.15 on Windows.
- API keys:

| Variable | Needed | Where to get it |
|---|---|---|
| `NVIDIA_API_KEY` | Yes | [build.nvidia.com](https://build.nvidia.com) |
| `TAVILY_API_KEY` | For topics that need research | [tavily.com](https://tavily.com) |
| `GOOGLE_API_KEY` | Only for images; the project needs billing enabled | [Google AI Studio](https://aistudio.google.com) |

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/Davender-1565/Blog_writing_agent.git
   cd Blog_writing_agent
   ```

2. Create and activate a virtual environment.

   Windows (PowerShell):

   ```powershell
   python -m venv bwa_env
   bwa_env\Scripts\Activate.ps1
   ```

   macOS or Linux:

   ```bash
   python3 -m venv bwa_env
   source bwa_env/bin/activate
   ```

3. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Create a file named `.env` in the project folder with your keys:

   ```
   NVIDIA_API_KEY=your-nvidia-key
   TAVILY_API_KEY=your-tavily-key
   GOOGLE_API_KEY=your-google-key
   ```

   `.env` is listed in `.gitignore`, so it is not committed. Never share your keys.

## Using the app

Run this from the project folder:

```bash
python -m streamlit run bwa_frontend.py
```

Your browser opens the app, usually at `http://localhost:8501`.

1. Enter a topic in the sidebar.
2. Set the as-of date. The agent uses it to judge what "latest" means.
3. Click **Generate Blog** and follow the progress.

The result appears in five tabs:

| Tab | Shows |
|---|---|
| **Plan** | Title, audience, tone and the planned sections |
| **Evidence** | The web sources that were used |
| **Markdown Preview** | The finished post, with buttons to download it alone or bundled with the images |
| **Images** | The image plan and the contents of `images/` |
| **Logs** | The output of each step |

Posts are saved in the project folder as `<blog title>.md`. To reopen one, choose it under **Past blogs** and click **Load selected blog**.

## Using the notebook

`bwa_research_and_image_generation.ipynb` contains the same pipeline, one step per cell, which makes it the easier place to learn how the agent works or to experiment.

1. Open it in VS Code or Jupyter and select the `bwa_env` environment.
2. Make sure the API keys are available as environment variables. The notebook does not load `.env` itself. VS Code's Python tools can load it for you; elsewhere, add this to the first cell:

   ```python
   from dotenv import load_dotenv
   load_dotenv()
   ```

3. Change the topic in the last code cell, then run all cells:

   ```python
   run("Transformer Architecture")
   ```

You can also call the pipeline from your own Python code:

```python
from bwa_backend import app

result = app.invoke({
    "topic": "How vector databases work",
    "as_of": "2026-12-26",
    "sections": [],
})
print(result["final"])
```

Every run makes real API calls, which count towards your quotas.

## Project structure

```
Blog_writing_agent/
├── bwa_backend.py                            # The agent pipeline, used by the app
├── bwa_frontend.py                           # Streamlit web app
├── bwa_research_and_image_generation.ipynb   # The same pipeline as a notebook
├── requirements.txt                          # Python dependencies
├── CLAUDE.md                                 # Project notes for the Claude Code assistant
├── images/                                   # Generated images (created when needed)
└── *.md                                      # Generated blog posts
```

The backend and the notebook are kept in step: a change to one should be made in the other. The only intended difference is that the backend passes the as-of date to the prompts.

## Customizing

These settings are all in `bwa_backend.py`:

| To change | Edit |
|---|---|
| Language model | `llm = ChatNVIDIA(...)` |
| When research is used | `ROUTER_SYSTEM` |
| Number, length and style of sections | `ORCH_SYSTEM` |
| Writing style and citation rules | `WORKER_SYSTEM` |
| Search results per query | `max_results` in `research_node` |
| Maximum number of images | `MAX_IMAGES` and the limit in `DECIDE_IMAGES_SYSTEM` |
| Image model | `_gemini_generate_image_bytes` |

`ROUTER_SYSTEM`, `ORCH_SYSTEM` and `WORKER_SYSTEM` all refer to the three modes, so keep them consistent with each other.

## Design notes

A few choices in the code solve problems found while building it:

- **Thinking mode is off.** Nemotron can spend its whole token or time limit on hidden reasoning and return nothing.
- **Structured output goes through `structured_call()`.** LangChain's `with_structured_output()` hid the real error behind a misleading one for this model. The helper also writes the JSON schema into the prompt, because the model otherwise sometimes returned only blank space.
- **The model never returns the full post when planning images.** It once replaced a whole post with a one-line summary. It now returns only image details, and Python places the images.
- **File names are cleaned.** On Windows, a `:` in a file name leaves a file that looks empty.

## Limitations

- **Check the facts before publishing.** Posts are written by AI. They can contain wrong claims, figures or citations, even when sources are listed.
- **Images need a paid Gemini key.** Gemini's free tier had no image quota when checked in December 2026. If an image fails, the post is still saved, with an `[IMAGE GENERATION FAILED]` note in its place.
- **Image files can be reused by mistake.** If `images/` already contains a file with the same name, it is used again, even if it came from another post. Clear the folder between posts to avoid this.
- **Same title, same file.** A new post with the same title overwrites the old one.
- **No automated tests.** Changes are checked by running the pipeline.

## Troubleshooting

| Problem | What to do |
|---|---|
| `429` error from NVIDIA | You have sent too many requests. Wait a minute and try again. |
| `429 RESOURCE_EXHAUSTED` in an image note | Enable billing for your Gemini project. |
| `LLM did not return a valid ...` | Run it again. If `finish_reason=length` keeps appearing, the reply hit the `max_tokens` limit. |
| The Evidence tab is empty | The router judged that no research was needed. Mention a year or "latest" in the topic if you want current sources. |
| The model is not found | NVIDIA retires models over time. Choose a current one at [build.nvidia.com](https://build.nvidia.com) and update `llm`. |
| Deprecation warnings for `TavilySearchResults` or `max_tokens` | You can ignore these for now. |
