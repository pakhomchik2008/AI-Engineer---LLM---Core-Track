# WaitLab Coach (reference version)

An interview-puzzle coach built from everything in Week 1 and Week 2 Days 1–3. It grew out of your `personal_projects/waitlab_explorer` idea.

1. **Load puzzles**: paste a puzzle page URL. The app scrapes it, and an LLM returns the puzzles as JSON.
2. **Coach**: pick a puzzle and chat. The coach nudges you, gives one hint when you ask, checks your answer with extra reasoning, and only reveals the solution when you give up.
3. **Debate**: two different models argue about the solution, a Solver and a Skeptic.

## Run it

From the repo root (`llm_engineering`), with your usual `.venv`:

```bash
uv run python personal_projects/waitlab_coach/reference/app.py
```

It reads keys from the repo's `.env`. Any of these work, and only models with a key show up in the dropdowns:
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`, `OPENROUTER_API_KEY`. Llama 3.2 through Ollama is always listed (run `ollama serve` and `ollama pull llama3.2` first).
Optional: set `APP_USER` and `APP_PASSWORD` in `.env` to put a login in front of the app.

## Where each topic lives

| Topic | File | What to look at |
| --- | --- | --- |
| `.env` keys, `load_dotenv` | `config.py` | top of file |
| OpenAI-compatible endpoints (`base_url`) | `config.py` | `CLIENTS` |
| Ollama (local, free, private) | `config.py` | `CLIENTS["ollama"]` |
| OpenRouter as a router | `config.py` | `CLIENTS["openrouter"]` |
| `reasoning_effort` / inference-time scaling | `config.py`, `coach.py` | `call_args`, `effort == "auto"` |
| Scraping with requests + BeautifulSoup | `scraper.py` | `fetch_page` |
| Truncating input to control tokens | `scraper.py` | `max_chars` |
| One-shot prompting | `puzzles.py`, `coach.py` | `EXTRACT_SYSTEM`, `COACH_RULES` example |
| JSON mode + `json.loads` | `puzzles.py` | `extract_puzzles` |
| Multi-call pipeline (call 1 feeds call 2) | `puzzles.py` then `coach.py` | extracted puzzle becomes the coach's context |
| Tokens with tiktoken | `puzzles.py`, `coach.py` | `count_tokens`, the footer under each reply |
| Stateless calls, resending history | `coach.py` | `coach_reply` builds system + history + message |
| System prompt with rules and persona | `coach.py` | `COACH_RULES` |
| Dynamic context injection | `coach.py` | `TRIGGERS` |
| Prompt caching order (static first) | `coach.py` | comment above `COACH_RULES` |
| Streaming with `delta.content or ""` | `config.py` | `stream` |
| Bot-vs-bot with flipped roles | `debate.py` | `messages_for` |
| Several providers side by side | `debate.py` | Solver and Skeptic can be different models |
| Gradio inputs, outputs, `yield`, `yield from` | `app.py` | `load_puzzles`, `debate`, `chat` |
| `gr.ChatInterface` + `chat(message, history)` | `app.py` | Coach tab |
| `launch(inbrowser=True, auth=...)` | `app.py` | bottom |

The one new thing is `gr.Blocks` with tabs, which lets three screens share dropdowns. You'll meet it properly in Week 2 Day 4.

## Build it yourself first

See `../MILESTONES.md`. This folder is the answer key.

## Stretch goals

- Swap `ask()` for LiteLLM's `completion()` and show the real cost of each reply.
- Ask the coach for a final score out of 10 as JSON and keep a progress log.
- Add a third debater (Judge) using the "whole transcript in one user prompt" pattern.
- Use Anthropic's native SDK with `cache_control` to see cached tokens in `usage`.
