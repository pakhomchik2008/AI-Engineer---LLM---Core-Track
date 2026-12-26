"""Football analytics chat.

Ask a question, get an answer, and see the players and the result table.
"""
import gradio as gr
import pandas as pd
from dotenv import load_dotenv

from implementation.answer import answer_question, explain_data, con

load_dotenv(override=True)

MAX_ROWS = 50

PROFILE_COLUMNS = [
    "name",
    "date_of_birth",
    "city_of_birth",
    "country_of_citizenship",
    "position",
    "current_club_name",
    "height_in_cm",
    "market_value_in_eur",
    "image_url",
]


def put_message(message: str, history: list):
    return "", history + [{"role": "user", "content": message}]


def _name_column(df: pd.DataFrame) -> str | None:
    for col in ("name", "player_name"):
        if col in df.columns:
            return col
    return None


def players_from_result(df: pd.DataFrame, *texts: str) -> pd.DataFrame:
    """Players mentioned by the result rows, or by name in the question/answer."""
    if df is not None and len(df) and "player_id" in df.columns:
        ids = [int(x) for x in df["player_id"].dropna().unique().tolist()][:12]
        if ids:
            placeholders = ", ".join("?" for _ in ids)
            return con.execute(
                f"""
                SELECT name, current_club_name, position, market_value_in_eur, image_url
                FROM players
                WHERE player_id IN ({placeholders}) AND image_url IS NOT NULL
                """,
                ids,
            ).df()

    names = []
    name_col = _name_column(df) if df is not None else None
    if name_col:
        names = [str(x) for x in df[name_col].dropna().unique().tolist()][:12]

    if names:
        placeholders = ", ".join("?" for _ in names)
        found = con.execute(
            f"""
            SELECT DISTINCT ON (name) name, current_club_name, position, market_value_in_eur, image_url
            FROM players
            WHERE name IN ({placeholders}) AND image_url IS NOT NULL
            """,
            names,
        ).df()
        if len(found):
            return found

    blob = " ".join(t for t in texts if t)
    if not blob.strip():
        return pd.DataFrame()
    # Fallback: names that appear in the question or the answer.
    return con.execute(
        """
        SELECT name, current_club_name, position, market_value_in_eur, image_url
        FROM players
        WHERE image_url IS NOT NULL
          AND length(name) >= 5
          AND ? ILIKE '%' || name || '%'
        ORDER BY market_value_in_eur DESC NULLS LAST
        LIMIT 8
        """,
        [blob],
    ).df()


def gallery_items(players: pd.DataFrame) -> list:
    items = []
    for row in players.itertuples(index=False):
        caption = row.name
        if getattr(row, "current_club_name", None):
            caption += f" · {row.current_club_name}"
        items.append((row.image_url, caption))
    return items


def order_players(players: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Keep photo order the same as the result rows."""
    if players is None or len(players) == 0:
        return players
    name_col = _name_column(df) if df is not None else None
    if not name_col:
        return players
    order = {str(name): i for i, name in enumerate(df[name_col].tolist())}
    out = players.copy()
    out["_ord"] = out["name"].map(lambda n: order.get(str(n), 999))
    return out.sort_values("_ord").drop(columns=["_ord"])


def analytics_table(df: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Show the query result, filled out with player profile columns when the rows are players."""
    profile_cols = ["name", "current_club_name", "position", "market_value_in_eur"]
    if (df is None or len(df) == 0) and players is not None and len(players):
        return players[[c for c in profile_cols if c in players.columns]]

    view = df.head(MAX_ROWS).copy() if df is not None else pd.DataFrame()
    name_col = _name_column(view)

    # A thin answer such as only the club name still gets a full player row.
    if players is not None and len(players) and (name_col is None or len(view.columns) <= 2):
        profile = players[[c for c in profile_cols if c in players.columns]].copy()
        return profile

    if name_col and players is not None and len(players):
        profile = players.drop(columns=["image_url"], errors="ignore")
        extra = [c for c in profile.columns if c != "name" and c not in view.columns]
        if extra:
            view = view.merge(profile[["name"] + extra], how="left", left_on=name_col, right_on="name")
            if name_col != "name" and "name" in view.columns:
                view = view.drop(columns=["name"])
    if "club_name" in view.columns and "current_club_name" in view.columns:
        view = view.drop(columns=["current_club_name"])
    return view.drop(columns=["image_url"], errors="ignore")


def respond(history: list):
    user_message = history[-1]["content"]
    prior = history[:-1]

    answer, _sql, df, related = answer_question(user_message, prior)
    history.append({"role": "assistant", "content": answer})

    # Primary rows first; graph neighbors add the players connected to that answer.
    players = order_players(players_from_result(df, user_message, answer), df)
    related_players = players_from_result(related, user_message, answer)
    if related_players is not None and len(related_players):
        players = pd.concat([players, related_players], ignore_index=True).drop_duplicates(subset=["name"])
    table = analytics_table(df, players)
    if (df is None or _name_column(df) is None) and related is not None and len(related):
        table = related.head(MAX_ROWS)
    insight = explain_data(user_message, table if len(table) else df)
    photos = gallery_items(players)

    return (
        history,
        gr.update(value=photos, visible=bool(photos)),
        insight,
        table,
    )


CSS = """
.gradio-container { max-width: 1440px !important; }
#hero { padding: 8px 4px 0 4px; }
#hero h1 { margin-bottom: 4px; }
"""


def main():
    theme = gr.themes.Soft(
        primary_hue="emerald",
        secondary_hue="slate",
        font=["Inter", "system-ui", "sans-serif"],
    )

    with gr.Blocks(title="Football Analytics", theme=theme, css=CSS, fill_height=True) as ui:
        gr.Markdown(
            "# Football Analytics\n"
            "Ask about players, clubs, matches and transfers. "
            "The panel shows every player in the answer, a short reading of the result, and the full table.",
            elem_id="hero",
        )

        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=640,
                    type="messages",
                    show_copy_button=True,
                )
                message = gr.Textbox(
                    placeholder="Which player has the highest market value?",
                    show_label=False,
                    autofocus=True,
                )
                send = gr.Button("Ask", variant="primary")
                gr.Examples(
                    examples=[
                        "Which player has the highest market value?",
                        "Top 5 most valuable players and their clubs",
                        "Tell me about Haaland",
                        "Which club spent the most on transfers?",
                    ],
                    inputs=message,
                )

            with gr.Column(scale=3):
                photos = gr.Gallery(
                    label="Players",
                    visible=False,
                    columns=4,
                    height=280,
                    object_fit="cover",
                    preview=True,
                )
                insight = gr.Markdown("*Ask a question to see the reading of the result.*")
                table = gr.Dataframe(
                    label="Result table",
                    wrap=True,
                    interactive=False,
                    max_height=360,
                )

        submit = message.submit(
            put_message, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(
            respond, inputs=chatbot, outputs=[chatbot, photos, insight, table]
        )
        send.click(
            put_message, inputs=[message, chatbot], outputs=[message, chatbot]
        ).then(
            respond, inputs=chatbot, outputs=[chatbot, photos, insight, table]
        )

    ui.launch(inbrowser=True)


if __name__ == "__main__":
    main()
