"""
puzzles.py - turn a puzzle web page into a list of puzzles.  Milestone 3 (workbook B8, B9, E6)
"""
import json
import tiktoken
from config import ask
from scraper import fetch_page

ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text):
    # TODO M3.1 (Workbook B8)
    pass


# A few puzzles so the app works before you scrape anything. Add your favourites.
STARTER_PUZZLES = [
    {"title": "Three light switches",
     "statement": "Outside a closed room are three switches. Exactly one controls the bulb inside. "
                  "You may flip switches as you like, then enter the room once. How do you find the right switch?"},
    {"title": "Bat and ball",
     "statement": "A bat and a ball cost $1.10 together. The bat costs $1.00 more than the ball. "
                  "How much does the ball cost?"},
]

# TODO M3.2: a system prompt that extracts puzzles and shows ONE example of the JSON:
#   {"puzzles": [{"title": "...", "statement": "..."}]}       (Workbook B9: one-shot prompting)
EXTRACT_SYSTEM = """
"""


def extract_puzzles(url, model_label):
    """Scrape url, ask for JSON, return (list of puzzle dicts, a short report string
    that says how many puzzles were found and how many tokens the page was)."""
    # TODO M3.3
    pass
