# Build WaitLab Coach yourself

You'll build an interview-puzzle coach: it reads puzzles from a web page, coaches you through one in a chat (hints, answer checking, solution only when you give up), and lets two models debate the answer.

The files in this folder are **starters**: signatures, docstrings and `TODO`s, no solutions. A finished version is in `reference/`. Rule: open a reference file only after you've been stuck on one TODO for 15 minutes, read just the part you need, close it, and write it yourself.

Do the workbook (`practice/week1_2_workbook.ipynb`) first. Every milestone reuses exercises from it.

## Milestone 1: talk to any model (`config.py`)
Reuses B2, B5, B7, W5, W8, E1, E2, E4.
- [ ] Build `CLIENTS` from your `.env` keys, plus Ollama.
- [ ] Fill `ALL_MODELS` with at least two providers.
- [ ] Write `ask()` and `stream()`.
- **Done when:** in a notebook, `ask("<your label>", [{"role": "user", "content": "Tell me a joke"}])` works for two providers, and `for t in stream(...): print(t)` shows growing text with no `None`.
- Think: why does `stream()` yield the text *so far* and not each new piece?

## Milestone 2: scrape a page (`scraper.py`)
Reuses Week 1 Day 1 and Day 5.
- [ ] `fetch_page(url)` returns the text (truncated) and absolute links.
- **Done when:** `fetch_page("https://brainstellar.com")` prints readable text and full `https://` links.
- Think: what happens on a JavaScript-heavy site? Try one.

## Milestone 3: puzzles as JSON (`puzzles.py`)
Reuses B8, B9, E6, W3.
- [ ] `count_tokens`.
- [ ] `EXTRACT_SYSTEM` with one example of the JSON (one-shot).
- [ ] `extract_puzzles` uses JSON mode and `json.loads`, and drops puzzles with no title or statement.
- **Done when:** a real puzzle page gives you a list of dicts, and the report says how many tokens the page was.
- Think: what would you do if a model wraps its JSON in ```json fences? (Some do, even in JSON mode.)

## Milestone 4: the coach (`coach.py`)
Reuses B3, B10, B13, B14, W2, W6, W7.
- [ ] `COACH_RULES` with persona, rules and one example exchange.
- [ ] `TRIGGERS` for hint, give up, and "my answer is".
- [ ] `system_prompt_for` = rules first, then the puzzle, then injected instructions.
- [ ] `coach_reply` streams, picks reasoning effort, and adds a token footer.
- **Done when:** in a notebook, you can run 3 turns by hand, keeping your own `history` list, and the 3rd reply refers to something from the 1st.
- Think: why must the rules come before the puzzle text for prompt caching?

## Milestone 5: the debate (`debate.py`)
Reuses B11, B12, E7.
- [ ] `messages_for` gets the roles right for both bots.
- [ ] `run_debate` yields the growing transcript.
- **Done when:** you print `[m["role"] for m in messages_for(...)]` for each bot in rounds 1 and 2, and every list ends with `user`. Then run a 2-round debate between two different providers.

## Milestone 6: the UI (`app.py`)
Reuses B6, B14, B15.
- [ ] One `ChatInterface` with a fixed puzzle.
- [ ] Dropdowns for puzzle, model and effort as `additional_inputs`.
- [ ] Debate screen.
- [ ] Load puzzles screen, all in `gr.Blocks` tabs. This is the only new concept; look it up.
- [ ] Optional login from `.env`.
- **Done when:** you can load puzzles from a URL, chat about one, and watch a debate, all in the browser.

## Stretch goals
- Use LiteLLM's `completion()` and show the real cost per reply.
- At the end of a chat, ask for a JSON score `{"score": 7, "feedback": "..."}` and save it to a file.
- Add a third bot, a Judge, using the "whole transcript in one prompt" pattern (B12).
- Compare `reasoning_effort="none"` vs `"medium"` on the same puzzle and note which gets it right.
