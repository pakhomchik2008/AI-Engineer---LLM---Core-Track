"""Pro Text-to-SQL football assistant over DuckDB.

Pipeline (SQL version of the week5 pro RAG):
  rewrite_query -> run_sql twice -> merge_results -> rerank_rows -> answer
"""
from pathlib import Path
import glob
import os

import duckdb
import pandas as pd
from dotenv import load_dotenv, find_dotenv
from litellm import completion
from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential

load_dotenv(find_dotenv(), override=True)

MODEL = "openai/gpt-6-luna"
FINAL_K = 10

KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge-base"
# In-memory by default so apps never fight the notebook over the football.duckdb file lock.
# Set FOOTBALL_DB=/path/to.duckdb to use a persistent file instead.
DB_PATH = os.environ.get("FOOTBALL_DB", ":memory:")

wait = wait_exponential(multiplier=1, min=2, max=30)

# Short notes so the SQL model knows what each table is and how to join it.
TABLE_NOTES = {
    "players": "One row per footballer. Join clubs on players.current_club_id = clubs.club_id. position is Attack, Defender, Midfield, or Goalkeeper.",
    "clubs": "One row per club. Join competitions on clubs.domestic_competition_id = competitions.competition_id.",
    "competitions": "One row per competition / league.",
    "countries": "One row per country.",
    "national_teams": "One row per national team. Join players on players.current_national_team_id = national_teams.national_team_id.",
    "games": "One row per match. Join clubs on home_club_id / away_club_id. Join competitions on competition_id.",
    "club_games": "One row per club in a match. Join clubs on club_id, games on game_id.",
    "appearances": "One row per player appearance in a match. Join players on player_id, games on game_id. goals and assists live here.",
    "game_events": "Match events such as goals, cards, substitutions. Join games on game_id, players on player_id.",
    "game_lineups": "Starting / bench lineups. Join games on game_id, players on player_id.",
    "player_valuations": "Market value history. Join players on player_id. Latest value is also on players.market_value_in_eur.",
    "transfers": "Player transfers. Join players on player_id. transfer_fee is the fee paid. to_club_name is the buying club.",
}


# --------------------------------------------------------------------------- #
# DuckDB setup
# --------------------------------------------------------------------------- #
def build_connection() -> duckdb.DuckDBPyConnection:
    """Open DuckDB; create a table per CSV only if the DB is empty (skip re-ingest)."""
    con = duckdb.connect(DB_PATH)
    existing = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    csv_files = sorted(glob.glob(str(KNOWLEDGE_DIR / "**" / "*.csv"), recursive=True))
    for path in csv_files:
        table = Path(path).stem
        if table in existing:
            continue
        safe_path = path.replace("'", "''")
        con.execute(
            f"CREATE OR REPLACE TABLE {table} AS "
            f"SELECT * FROM read_csv_auto('{safe_path}', ignore_errors=true)"
        )
    return con


def build_schema(con: duckdb.DuckDBPyConnection) -> str:
    """Schema text: table purpose, join hints, then columns and types."""
    blocks = []
    for t in [r[0] for r in con.execute("SHOW TABLES").fetchall()]:
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        col_str = ", ".join(f"{c[0]} {c[1]}" for c in cols)
        note = TABLE_NOTES.get(t, "")
        header = f"{t}: {note}" if note else t
        blocks.append(f"{header}\n  columns: {col_str}")
    return "\n\n".join(blocks)


con = build_connection()
schema = build_schema(con)


# --------------------------------------------------------------------------- #
# Text -> SQL
# --------------------------------------------------------------------------- #
SQL_SYSTEM = (
    "You are an expert DuckDB SQL analyst. "
    "Given a database schema and a question, return a SINGLE valid DuckDB SQL query that answers it. "
    "Rules: return ONLY the SQL, no explanation, no markdown fences. "
    "Use only the tables and columns from the schema. "
    "Join only when the question needs columns from another table. "
    "Prefer explicit JOINs on the *_id keys described in the schema. "
    "For a simple count or group-by on one table, query that table alone. "
    "Add LIMIT 50 unless the question needs an aggregate."
)


def clean_sql(text: str) -> str:
    """Strip ```sql ... ``` fences and extra whitespace."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lower().startswith("sql"):
            text = text[3:]
    return text.strip().rstrip(";").strip()


@retry(wait=wait)
def question_to_sql(question: str, error: str | None = None) -> str:
    user = f"Database schema:\n{schema}\n\nQuestion: {question}"
    if error:
        user += f"\n\nYour previous SQL failed with this error, fix it:\n{error}"
    messages = [
        {"role": "system", "content": SQL_SYSTEM},
        {"role": "user", "content": user},
    ]
    resp = completion(model=MODEL, messages=messages)
    return clean_sql(resp.choices[0].message.content)


def run_sql(question: str, max_retries: int = 2):
    """question -> SQL -> (sql, DataFrame) with auto-repair of broken SQL."""
    error = None
    last_sql = ""
    for _ in range(max_retries + 1):
        last_sql = question_to_sql(question, error)
        try:
            return last_sql, con.execute(last_sql).df()
        except Exception as e:
            error = str(e)
    raise RuntimeError(f"Failed to get working SQL. Last SQL: {last_sql}. Error: {error}")


def try_run_sql(question: str):
    """Like run_sql, but return None instead of raising so the other query can still answer."""
    try:
        return run_sql(question)
    except Exception as e:
        print(f"[sql failed for {question!r}] {e}")
        return None


# --------------------------------------------------------------------------- #
# Rewrite -> double retrieval -> merge -> rerank
# --------------------------------------------------------------------------- #
def history_to_text(history: list) -> str:
    lines = []
    for h in history or []:
        if isinstance(h, dict):
            lines.append(f"{h.get('role', 'user')}: {h.get('content', '')}")
        else:
            user_msg, assistant_msg = h
            if user_msg:
                lines.append(f"user: {user_msg}")
            if assistant_msg:
                lines.append(f"assistant: {assistant_msg}")
    return "\n".join(lines)


REWRITE_SYSTEM = (
    "You rewrite a football question into ONE short, specific question that a SQL query can answer. "
    "Use the chat history to resolve pronouns and missing names ('his club' -> 'Erling Haaland'). "
    "Keep names, numbers, and the exact fact requested. "
    "If the question is already specific, return it unchanged. Return ONLY the question."
)


@retry(wait=wait)
def rewrite_query(message: str, history: list | None = None) -> str:
    """Always rewrite, even with empty history, into a specific standalone question."""
    history = history or []
    user = f"Chat history:\n{history_to_text(history) or '(none)'}\n\nQuestion: {message}\n\nStandalone question:"
    resp = completion(
        model=MODEL,
        messages=[
            {"role": "system", "content": REWRITE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )
    rewritten = resp.choices[0].message.content.strip()
    return rewritten or message


def combined_question(message: str, history: list | None = None) -> str:
    """Notebook-friendly alias for rewrite_query."""
    return rewrite_query(message, history)


def merge_results(original_df, rewritten_df):
    """Union two SQL results. Same columns: concat and drop duplicates. Different columns: keep the rewritten frame if it has rows."""
    if original_df is None or len(original_df) == 0:
        return rewritten_df if rewritten_df is not None else pd.DataFrame()
    if rewritten_df is None or len(rewritten_df) == 0:
        return original_df
    if list(original_df.columns) == list(rewritten_df.columns):
        return pd.concat([rewritten_df, original_df], ignore_index=True).drop_duplicates()
    return rewritten_df


class RowOrder(BaseModel):
    """1-based row numbers to keep, most relevant first."""

    order: list[int] = Field(description="Row numbers to keep, most relevant first, using the numbers shown")


@retry(wait=wait)
def rerank_rows(question: str, df: pd.DataFrame) -> pd.DataFrame:
    """If there are more than FINAL_K rows, keep the ones that answer the question."""
    if df is None or len(df) <= FINAL_K:
        return df if df is not None else pd.DataFrame()

    numbered = []
    preview = df.head(50)
    for i, row in enumerate(preview.itertuples(index=False), start=1):
        numbered.append(f"{i}: " + ", ".join(str(v) for v in row))

    messages = [
        {
            "role": "system",
            "content": (
                "You rank SQL result rows by how well they answer the question. "
                "Return the row numbers to keep, most relevant first. "
                f"Keep at most {FINAL_K} rows. Include only numbers from the list."
            ),
        },
        {
            "role": "user",
            "content": f"Question: {question}\n\nRows:\n" + "\n".join(numbered),
        },
    ]
    try:
        resp = completion(model=MODEL, messages=messages, response_format=RowOrder)
        order = RowOrder.model_validate_json(resp.choices[0].message.content).order
        kept = []
        for n in order:
            if 1 <= n <= len(preview) and n not in kept:
                kept.append(n)
            if len(kept) >= FINAL_K:
                break
        if not kept:
            return preview.head(FINAL_K)
        return preview.iloc[[n - 1 for n in kept]].reset_index(drop=True)
    except Exception as e:
        print(f"[rerank failed] {e}")
        return preview.head(FINAL_K)


def fetch_rows(message: str, history: list | None = None):
    """Rewrite, retrieve twice, merge, rerank. Returns (rewritten_question, sql_text, dataframe)."""
    rewritten = rewrite_query(message, history)
    original = try_run_sql(message)
    rewritten_hit = try_run_sql(rewritten) if rewritten.strip() != message.strip() else original

    if original is None and rewritten_hit is None:
        raise RuntimeError("Both SQL retrievals failed.")

    sql_parts = []
    df1 = df2 = None
    if original is not None:
        sql_parts.append(original[0])
        df1 = original[1]
    if rewritten_hit is not None and rewritten_hit is not original:
        sql_parts.append(rewritten_hit[0])
        df2 = rewritten_hit[1]
    elif rewritten_hit is original:
        df2 = df1

    df = merge_results(df1, df2)
    df = rerank_rows(rewritten, df)
    sql_text = "\n\n-- rewritten query --\n\n".join(sql_parts) if len(sql_parts) > 1 else sql_parts[0]
    return rewritten, sql_text, df


# --------------------------------------------------------------------------- #
# Answer
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = (
    "You are a knowledgeable football assistant. "
    "Your answer will be evaluated for accuracy, relevance and completeness, "
    "so answer only the question and answer it fully. "
    "Use ONLY the SQL result provided. If the result does not contain the answer, say so. "
    "Be concise and factual. Answer in the user's language."
)


def make_answer_messages(message: str, history: list, rewritten: str, sql: str, df: pd.DataFrame) -> list:
    context = df.head(FINAL_K).to_string(index=False) if df is not None and len(df) else "(no rows)"
    messages = [{"role": "system", "content": ANSWER_SYSTEM}]
    for h in history:
        if isinstance(h, dict):
            messages.append({"role": h.get("role", "user"), "content": h.get("content", "")})
        else:
            user_msg, assistant_msg = h
            if user_msg:
                messages.append({"role": "user", "content": user_msg})
            if assistant_msg:
                messages.append({"role": "assistant", "content": assistant_msg})
    messages.append({
        "role": "user",
        "content": (
            f"Question: {message}\n\n"
            f"Interpreted as: {rewritten}\n\n"
            f"Extract from SQL:\n{sql}\n\n"
            f"SQL result:\n{context}\n\n"
            "Write the final answer."
        ),
    })
    return messages


@retry(wait=wait)
def answer_question(message: str, history: list | None = None) -> tuple[str, str, object]:
    """Full pro loop. Returns (answer_text, sql_used, result_dataframe)."""
    history = history or []
    rewritten, sql, df = fetch_rows(message, history)
    messages = make_answer_messages(message, history, rewritten, sql, df)
    resp = completion(model=MODEL, messages=messages)
    return resp.choices[0].message.content, sql, df


EXPLAIN_SYSTEM = (
    "You turn raw SQL result rows into a short, friendly explanation in prose. "
    "Use ONLY the facts present in the data - never invent birth dates, clubs, or numbers that aren't there. "
    "If a row is a football player, write a short profile: when and where he was born, nationality, "
    "position, height, current club, and his market value. Skip any fact that is missing (null). "
    "Write 2-4 natural sentences. Answer in the user's language."
)


@retry(wait=wait)
def explain_data(question: str, df) -> str:
    """Explain the same rows the answer was based on."""
    if df is None or len(df) == 0:
        return "No matching data was found for this question."
    preview = df.head(FINAL_K).to_string(index=False)
    messages = [
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nData rows:\n{preview}\n\nExplain this data in natural language."},
    ]
    resp = completion(model=MODEL, messages=messages)
    return resp.choices[0].message.content.strip()


if __name__ == "__main__":
    ans, sql, df = answer_question("Which player has the highest market value?")
    print("SQL:", sql)
    print("ROWS:", len(df))
    print("ANSWER:", ans)
