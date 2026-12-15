"""
puzzles.py - turn any puzzle web page into a clean list of puzzles.

Topics: LLM call #1 of a multi-step pipeline (W1 D5), one-shot prompting (W1 D5),
JSON mode + json.loads (W1 D5), token counting with tiktoken (W1 D4).
"""
import json
import tiktoken
from config import ask
from scraper import fetch_page

ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text):
    return len(ENCODING.encode(text))


# A small built-in set so the app works offline, before you scrape anything.
STARTER_PUZZLES = [
    {"title": "Three light switches",
     "statement": "Outside a closed room are three switches. Exactly one controls the single bulb inside. "
                  "You may flip the switches as you like, then enter the room once. How do you find the right switch?"},
    {"title": "Two burning ropes",
     "statement": "You have two ropes. Each takes exactly 60 minutes to burn, but they burn unevenly. "
                  "Using only a lighter, how do you measure exactly 45 minutes?"},
    {"title": "Coin flips",
     "statement": "You toss 2 fair coins. You are told at least one is heads. "
                  "What is the probability that the other one is tails?"},
    {"title": "Bookworm",
     "statement": "Two volumes stand side by side on a shelf, volume 1 on the left. Each has 2 cm of pages and "
                  "covers 2 mm thick. A worm bores from the first page of volume 1 to the last page of volume 2. "
                  "How far does it travel?"},
    {"title": "Bat and ball",
     "statement": "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. "
                  "How much does the ball cost?"},
]

# One-shot prompting: we show the model ONE example of the exact JSON we want.
EXTRACT_SYSTEM = """
You extract brain-teaser / interview puzzles from the text of a web page.
Ignore navigation, ads, comments and solutions. Rewrite each puzzle statement so it stands alone.
Return at most 10 puzzles. Respond only in JSON, exactly like this example:

{
  "puzzles": [
    {"title": "Two burning ropes", "statement": "You have two ropes that each take 60 minutes to burn unevenly. How do you measure 45 minutes?"}
  ]
}
"""


def extract_puzzles(url, model_label):
    """Scrape url, ask the LLM for structured JSON, return (puzzles, report)."""
    text, _links = fetch_page(url)
    user_prompt = f"Here is the text of the page {url}:\n\n{text}"
    reply = ask(
        model_label,
        [{"role": "system", "content": EXTRACT_SYSTEM},
         {"role": "user", "content": user_prompt}],
        response_format={"type": "json_object"},  # forces valid JSON (OpenAI, Gemini, Ollama)
    )
    reply = reply.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    puzzles = json.loads(reply)["puzzles"]  # string -> dict -> list
    puzzles = [p for p in puzzles if p.get("title") and p.get("statement")]
    report = (f"Found {len(puzzles)} puzzles on {url}. "
              f"The page text was about {count_tokens(user_prompt):,} tokens.")
    return puzzles, report
