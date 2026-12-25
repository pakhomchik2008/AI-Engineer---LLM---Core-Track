"""Text-to-SQL football assistant over DuckDB.

This module holds the reusable logic (shared by app.py and evaluation/eval.py):
load CSVs into DuckDB, turn a question into SQL, execute it, and phrase the answer.
"""
from pathlib import Path
import glob
import os

import duckdb
from dotenv import load_dotenv, find_dotenv
from litellm import completion
from langchain_chroma import Chroma
load_dotenv(find_dotenv(), override=True)

MODEL = "openai/gpt-6-luna"

from langchain_openai import ChatOpenAI, OpenAIEmbeddings


DB_NAME = str(Path(__file__).parent.parent / "vector_db")
embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever()
llm = ChatOpenAI(temperature=0, model_name=MODEL, reasoning_effort="none")

KNOWLEDGE_DIR = Path(__file__).parent.parent / "knowledge-base"
# In-memory by default so apps never fight the notebook over the football.duckdb file lock.
# Set FOOTBALL_DB=/path/to.duckdb to use a persistent file instead.
DB_PATH = os.environ.get("FOOTBALL_DB", ":memory:")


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
            continue  # already ingested, don't re-read the CSV
        safe_path = path.replace("'", "''")
        con.execute(
            f"CREATE OR REPLACE TABLE {table} AS "
            f"SELECT * FROM read_csv_auto('{safe_path}', ignore_errors=true)"
        )
    return con


def build_schema(con: duckdb.DuckDBPyConnection) -> str:
    """Text description of every table: name(column type, ...)."""
    lines = []
    for t in [r[0] for r in con.execute("SHOW TABLES").fetchall()]:
        cols = con.execute(f"DESCRIBE {t}").fetchall()
        col_str = ", ".join(f"{c[0]} {c[1]}" for c in cols)
        lines.append(f"{t}({col_str})")
    return "\n".join(lines)


# module-level singletons so importing modules share one connection + schema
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
    "Prefer explicit JOINs on *_id columns. Add LIMIT 50 unless the question needs an aggregate."
)


def clean_sql(text: str) -> str:
    """Strip ```sql ... ``` fences and extra whitespace."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lower().startswith("sql"):
            text = text[3:]
    return text.strip().rstrip(";").strip()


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
    for _ in range(max_retries + 1):
        sql = question_to_sql(question, error)
        try:
            return sql, con.execute(sql).df()
        except Exception as e:
            error = str(e)
    raise RuntimeError(f"Failed to get working SQL. Last error: {error}")


# --------------------------------------------------------------------------- #
# Chat history -> standalone question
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


COMBINE_SYSTEM = (
    "Given a chat history and a follow-up message, rewrite the follow-up into a SINGLE standalone "
    "question that can be fully understood without the history (resolve pronouns like 'his club'). "
    "If the message is already standalone, return it unchanged. Return ONLY the question."
)


def combined_question(message: str, history: list | None = None) -> str:
    """Combine chat history + new message into one standalone question."""
    if not history:
        return message
    messages = [
        {"role": "system", "content": COMBINE_SYSTEM},
        {"role": "user", "content": f"Chat history:\n{history_to_text(history)}\n\nFollow-up: {message}\n\nStandalone question:"},
    ]
    resp = completion(model=MODEL, messages=messages)
    return resp.choices[0].message.content.strip()


# --------------------------------------------------------------------------- #
# Full RAG loop
# --------------------------------------------------------------------------- #
ANSWER_SYSTEM = (
    "You answer football questions using the provided SQL result. "
    "Be concise and factual. Answer in the user's language."
)


def answer_question(message: str, history: list | None = None) -> tuple[str, str, object]:
    """Full loop: message (+history) -> standalone question -> SQL -> data -> answer.

    Returns (answer_text, sql_used, result_dataframe).
    """
    history = history or []
    standalone = combined_question(message, history)
    sql, df = run_sql(standalone)
    result_preview = df.head(50).to_string(index=False)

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
        "content": f"Question: {message}\n\nInterpreted as: {standalone}\n\n"
                   f"SQL used:\n{sql}\n\nSQL result:\n{result_preview}\n\nWrite the final answer.",
    })

    resp = completion(model=MODEL, messages=messages)
    return resp.choices[0].message.content, sql, df


EXPLAIN_SYSTEM = (
    "You turn raw SQL result rows into a short, friendly explanation in prose. "
    "Use ONLY the facts present in the data - never invent birth dates, clubs, or numbers that aren't there. "
    "If a row is a football player, write a short profile: when and where he was born, nationality, "
    "position, height, current club, and his market value. Skip any fact that is missing (null). "
    "Write 2-4 natural sentences. Answer in the user's language."
)


def explain_data(question: str, df) -> str:
    """Send the retrieved rows to the LLM and get a readable natural-language explanation."""
    if df is None or len(df) == 0:
        return "No matching data was found for this question."
    preview = df.head(50).to_string(index=False)
    messages = [
        {"role": "system", "content": EXPLAIN_SYSTEM},
        {"role": "user", "content": f"Question: {question}\n\nData rows:\n{preview}\n\nExplain this data in natural language."},
    ]
    resp = completion(model=MODEL, messages=messages)
    return resp.choices[0].message.content.strip()


RETRIEVAL_K = 10
def fetch_context(question: str) -> list[str]:
    """Retrieve relevant context documents for a question."""
    return retriever.invoke(question, k=RETRIEVAL_K)

    
if __name__ == "__main__":
    ans, sql, df = answer_question("Which player has the highest market value?")
    print("SQL:", sql)
    print("ANSWER:", ans)
