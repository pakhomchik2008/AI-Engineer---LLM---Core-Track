"""
app.py - WaitLab Coach: a Gradio app that ties weeks 1-2 together.

Run from the repo root with:  uv run python projects/waitlab_coach/app.py
Topics: gr.Interface-style inputs/outputs and launch options (W2 D2),
gr.ChatInterface with chat(message, history) (W2 D3), auth from .env (W2 D2).
"""
import os
import gradio as gr
from config import MODELS, DEFAULT_MODEL
from puzzles import STARTER_PUZZLES, extract_puzzles
from coach import coach_reply
from debate import run_debate

PUZZLES = {p["title"]: p for p in STARTER_PUZZLES}
MODEL_NAMES = list(MODELS)


def load_puzzles(url, model_label):
    """Tab 1 callback: scrape + extract, then refresh both puzzle dropdowns."""
    try:
        found, report = extract_puzzles(url, model_label)
    except Exception as error:  # bad URL, JS-only page, invalid JSON...
        return f"Couldn't load puzzles: {error}", gr.update(), gr.update()
    for p in found:
        PUZZLES[p["title"]] = p
    listing = "\n".join(f"- **{p['title']}**: {p['statement']}" for p in found)
    titles = list(PUZZLES)
    first = found[0]["title"] if found else titles[0]
    return (f"{report}\n\n{listing}",
            gr.update(choices=titles, value=first),
            gr.update(choices=titles, value=first))


def chat(message, history, puzzle_title, model_label, effort):
    """Tab 2: the ChatInterface callback. Extra inputs arrive after (message, history)."""
    yield from coach_reply(message, history, PUZZLES[puzzle_title], model_label, effort)


def debate(puzzle_title, solver_model, skeptic_model, rounds):
    yield from run_debate(PUZZLES[puzzle_title], solver_model, skeptic_model, rounds)


with gr.Blocks(title="WaitLab Coach") as app:
    gr.Markdown("# WaitLab Coach\nPractise interview puzzles with an AI coach, then watch two models debate the answer.")

    with gr.Tab("1. Load puzzles"):
        url = gr.Textbox(label="Puzzle page URL", placeholder="https://...")
        loader_model = gr.Dropdown(MODEL_NAMES, value=DEFAULT_MODEL, label="Model that reads the page")
        load_btn = gr.Button("Find puzzles", variant="primary")
        load_out = gr.Markdown("Five starter puzzles are already loaded. Add more from any puzzle page.")

    with gr.Tab("2. Coach"):
        puzzle = gr.Dropdown(list(PUZZLES), value=STARTER_PUZZLES[0]["title"], label="Puzzle")
        coach_model = gr.Dropdown(MODEL_NAMES, value=DEFAULT_MODEL, label="Coach model")
        effort = gr.Radio(["auto", "none", "low", "medium", "high"], value="auto",
                          label="Reasoning effort (models that support it)")
        gr.ChatInterface(
            fn=chat,
            type="messages",  # Gradio 5: history arrives as role/content dicts
            additional_inputs=[puzzle, coach_model, effort],
            textbox=gr.Textbox(placeholder="Try: How should I start? / Give me a hint / My answer is ... / I give up"),
        )

    with gr.Tab("3. Debate"):
        debate_puzzle = gr.Dropdown(list(PUZZLES), value=STARTER_PUZZLES[0]["title"], label="Puzzle")
        solver = gr.Dropdown(MODEL_NAMES, value=MODEL_NAMES[0], label="Solver model")
        skeptic = gr.Dropdown(MODEL_NAMES, value=MODEL_NAMES[-1], label="Skeptic model")
        rounds = gr.Slider(1, 4, value=2, step=1, label="Rounds")
        debate_btn = gr.Button("Start debate", variant="primary")
        debate_out = gr.Markdown()

    load_btn.click(load_puzzles, [url, loader_model], [load_out, puzzle, debate_puzzle])
    debate_btn.click(debate, [debate_puzzle, solver, skeptic, rounds], debate_out)


if __name__ == "__main__":
    user, password = os.getenv("APP_USER"), os.getenv("APP_PASSWORD")
    app.launch(inbrowser=True, auth=(user, password) if user and password else None)
