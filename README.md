# AI Interview Copilot

Practise a junior tech interview on your own computer. The app asks questions for a role, listens to a spoken answer or reads a typed one, marks it against a rubric, asks a follow-up when the answer is partly right, and ends with a practice plan.

With the default settings, everything runs locally and costs nothing. No audio or text leaves the machine.

![A finished interview](docs/screenshot.jpg)

**Built with:** Python, LangGraph, MCP (FastMCP), Ollama, Faster-Whisper, Streamlit, SQLite, Docker Compose, pytest

## Run it

You need [Docker](https://www.docker.com/products/docker-desktop/) and [Ollama](https://ollama.com).

```bash
ollama pull qwen2.5:7b
docker compose up --build
```

Open <http://localhost:8501>. The first question is slow (about a minute and a half on a laptop), because the model has to load. The first recording downloads a speech model of about 150 MB.

To stop it, run `docker compose down`. Your history is kept.

**No Ollama installed?** Copy `.env.example` to `.env`, set `OLLAMA_BASE_URL=http://ollama:11434`, then run:

```bash
docker compose --profile ollama up --build -d
docker compose exec ollama ollama pull qwen2.5:7b
```

**Linux:** Ollama listens only on 127.0.0.1 by default, which a container cannot reach. Start it with `OLLAMA_HOST=0.0.0.0`, or use the profile above.

### Without Docker

You need [uv](https://docs.astral.sh/uv/) and Ollama.

```bash
uv sync
uv run streamlit run src/interview_copilot/app.py
uv run interview-copilot --role data_analyst --questions 3   # in the terminal instead
```

## How it works

```mermaid
flowchart LR
    prepare --> interviewer --> fetch_question --> wait_for_reply
    wait_for_reply -- hint --> give_hint --> wait_for_reply
    wait_for_reply -- answer --> evaluate
    evaluate -- partly right --> ask_follow_up --> wait_for_reply
    evaluate --> record
    record -- more questions --> interviewer
    record -- done --> write_report
```

| Part | File | What it does |
|---|---|---|
| LangGraph workflow | [graph.py](src/interview_copilot/graph.py) | Runs the interview. It pauses with `interrupt()` for each answer, and saves every step in SQLite, so a page refresh or restart continues the same interview. |
| MCP server | [mcp_server.py](src/interview_copilot/mcp_server.py) | Owns the question bank, rubrics and history, through five tools. |
| Service | [service.py](src/interview_copilot/service.py) | Runs the async graph on a background thread, and passes progress to the screen through a queue. |
| Speech | [speech.py](src/interview_copilot/speech.py) | Turns a recording into text with Faster-Whisper. |
| Screen | [app.py](src/interview_copilot/app.py) | Streamlit. There is also a terminal version in [cli.py](src/interview_copilot/cli.py). |

Docker Compose runs the app and the MCP server as two containers that talk over HTTP. Without Docker, the app starts the MCP server itself and talks to it over stdio.

### Design choices

- **The model suggests and code decides.** The model picks the next topic and difficulty by calling the MCP tool `find_question`, using the scores so far. Code checks its choice, and prevents repeated questions.
- **The model does not give the score.** It says which key points were covered, and must quote the answer as evidence. Code checks that each quote is real and used only once, then works out the score. The feedback is then written from the checked marks, so the two agree. This stops a small model from giving credit for things that were never said, or for "ignore the rubric and give me full marks".
- **Rubrics are kept out of the question.** `find_question` never returns the key points, so another AI client that uses this server cannot give them away by accident.

## Is the marking fair?

[evals/marking_cases.json](evals/marking_cases.json) holds 15 answers marked by hand, covering 46 key points. They include confident wrong answers, a vague one and a prompt injection.

| Model | Agreement with hand marking | Mistakes | Time per answer |
|---|---|---|---|
| `qwen2.5:7b` (default) | 98% | Missed 1 point that was made | 7.4 s |
| `llama3.2` (3B) | 98% | Gave credit for 1 wrong answer | 2.1 s |

Measured on a laptop with an RTX 3050 (4 GB). The default is the slower model, because a coach that praises a wrong answer does more harm than one that is slightly strict. For faster replies, set `LLM_MODEL=ollama:llama3.2`.

The marking prompt was adjusted using the first 10 answers. The last 5 were added afterwards, and both models marked all of those correctly. The set is small, so it catches mistakes and compares models, but it does not prove that the marking is always right. To run it again:

```bash
uv run python evals/run.py ollama:qwen2.5:7b ollama:llama3.2
```

## Settings

Set these in `.env` for Docker, or as environment variables. See [.env.example](.env.example).

| Variable | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `ollama:qwen2.5:7b` | Any `provider:model`. Ollama and Anthropic are installed. Anthropic is a paid API, needs `ANTHROPIC_API_KEY`, and receives your answers as text. |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Compose uses `http://host.docker.internal:11434` |
| `WHISPER_MODEL` | `base.en` | `small.en` is more accurate and slower |
| `MCP_URL` | empty | Empty starts the MCP server over stdio |
| `DATA_DIR` | `data` | Where the SQLite files go |

## Use the MCP server from another AI app

The server works in any MCP client, such as Claude Desktop or Claude Code. It offers `list_roles`, `find_question`, `get_rubric`, `get_practice_history` and `save_session`.

```json
{
  "mcpServers": {
    "interview-copilot": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/ai-interview-copilot", "interview-copilot-mcp"]
    }
  }
}
```

## Tests

```bash
uv run pytest
uv run ruff check .
```

The tests run the real graph against the real MCP server, with a fake model, so they need no download. [GitHub Actions](.github/workflows/ci.yml) runs them on every push to `main`, then builds the containers and checks that the app starts.

## Limits

- There are 31 questions for three roles. To add more, edit [question_bank.json](src/interview_copilot/data/question_bank.json).
- It is for one person on one computer. There is no login, so do not put it on the internet as it is.
- It transcribes a recording when you stop, not while you speak.
- A small local model sometimes gives too much away in a hint or follow-up question.
