"""Football RAG — fully working chat app (Text-to-SQL over DuckDB).

Features:
  - multi-turn chat with memory (combined_question + text-to-SQL)
  - shows the SQL the model generated for transparency
  - when "Haaland" is mentioned, generates his picture via HuggingFace
"""
import os

import gradio as gr
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

from implementation.answer import answer_question, explain_data, con

load_dotenv(override=True)

# --------------------------------------------------------------------------- #
# Player image (triggered when Haaland is mentioned)
#   1. try HuggingFace AI generation (needs Inference Providers credits)
#   2. fall back to the real photo stored in players.image_url (free, always works)
# --------------------------------------------------------------------------- #
IMAGE_MODEL = "black-forest-labs/FLUX.1-schnell"
TRIGGER = "haaland"
_hf_client = InferenceClient(token=os.environ.get("HF_TOKEN"))



def fetch_player_photo(name_like: str) -> str | None:
    """Real player photo URL from the dataset."""
    try:
        row = con.execute(
            "SELECT image_url FROM players WHERE name ILIKE ? AND image_url IS NOT NULL LIMIT 1",
            [f"%{name_like}%"],
        ).fetchone()
        return row[0] if row else None
    except Exception:
        return None


def maybe_generate_image(*texts: str):
    """If any text mentions Haaland, show his picture (AI-generated, else real photo)."""
    blob = " ".join(t.lower() for t in texts if t)
    if TRIGGER not in blob:
        return gr.update(visible=False, value=None)

    # 1. try HuggingFace AI generation
    try:
        image = _hf_client.text_to_image(
            "Erling Haaland, Manchester City footballer, photorealistic portrait, stadium background",
            model=IMAGE_MODEL,
        )
        return gr.update(visible=True, value=image)
    except Exception as e:
        print(f"[HF image generation unavailable: {e}] -> falling back to real photo")

    # 2. fallback: real photo from the dataset (free)
    url = fetch_player_photo(TRIGGER)
    return gr.update(visible=bool(url), value=url)


# --------------------------------------------------------------------------- #
# Chat logic
# --------------------------------------------------------------------------- #
def put_message(message: str, history: list):
    return "", history + [{"role": "user", "content": message}]


MAX_ROWS = 20  # cap on how many result rows we show as "info" (analogous to week5 RETRIEVAL_K)


def format_source_info(sql: str, df, explanation: str) -> str:
    """Render source (SQL) + info (LLM explanation) as a single markdown text block.

    The raw rows go into a collapsible block so the panel reads like prose, not a grid.
    """
    total = len(df)
    shown = min(total, MAX_ROWS)
    md = "<h2 style='color:#059669;'>🔎 Source — SQL query</h2>\n\n"
    md += f"```sql\n{sql}\n```\n\n"
    md += "<h2 style='color:#059669;'>📊 Info — explanation</h2>\n\n"
    md += f"{explanation}\n\n"
    md += (
        f"<details><summary>Show raw data ({shown} of {total} row(s), max {MAX_ROWS})</summary>\n\n"
        f"```\n{df.head(MAX_ROWS).to_string(index=False)}\n```\n\n</details>\n"
    )
    return md


PROFILE_COLUMNS = [
    "date_of_birth",
    "city_of_birth",
    "country_of_citizenship",
    "position",
    "current_club_name",
    "height_in_cm",
]


def enrich_with_profile(df):
    """Add player profile columns for the explanation only. The panel still shows the SQL columns."""
    if df is None or len(df) == 0 or "name" not in df.columns:
        return df
    extra = [c for c in PROFILE_COLUMNS if c not in df.columns]
    if not extra:
        return df
    con.register("_result", df)
    select_extra = ", ".join(f"p.{c}" for c in extra)
    out = con.execute(
        f"""
        SELECT r.*, {select_extra}
        FROM _result AS r
        LEFT JOIN (SELECT DISTINCT ON (name) * FROM players) AS p ON p.name = r.name
        """
    ).df()
    con.unregister("_result")
    return out


def respond(history: list):
    """Answer the latest user message; expose source (SQL) + info (explanation) + image."""
    user_message = history[-1]["content"]
    prior = history[:-1]

    answer, sql, df = answer_question(user_message, prior)
    history.append({"role": "assistant", "content": answer})

    explanation = explain_data(user_message, enrich_with_profile(df))
    source_info = format_source_info(sql, df, explanation)
    image_update = maybe_generate_image(user_message, answer)
    return history, source_info, image_update


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def main():
    theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="slate",
        font=["Inter", "system-ui", "sans-serif"],
    )

    with gr.Blocks(title="⚽ Football RAG", theme=theme, fill_height=True) as ui:
        gr.Markdown(
            "# ⚽ Football RAG\n"
            "Ask about players, clubs, transfers and more — answered live from the data via **Text-to-SQL**. "
            "_Mention **Haaland** to see his picture._"
        )

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="💬 Conversation",
                    height=560,
                    type="messages",
                    show_copy_button=True,
                    avatar_images=(None, "https://cdn-icons-png.flaticon.com/512/889/889455.png"),
                )
                message = gr.Textbox(
                    placeholder="e.g. Which player has the highest market value?",
                    show_label=False,
                    autofocus=True,
                )
                gr.Examples(
                    examples=[
                        "Which player has the highest market value?",
                        "Which club spent the most on transfers?",
                        "Tell me about Haaland",
                        "How many players are there per position?",
                    ],
                    inputs=message,
                )

            with gr.Column(scale=2):
                player_image = gr.Image(
                    label="🖼️ Player", visible=False, height=320, show_download_button=True
                )
                source_info = gr.Markdown(
                    "*Source (SQL) and info (data) will appear here.*",
                    height=520,
                    container=True,
                )

        message.submit(
            put_message, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(
            respond, inputs=chatbot, outputs=[chatbot, source_info, player_image]
        )

    ui.launch(inbrowser=True)


if __name__ == "__main__":
    main()
