"""
coach.py - the chatbot that coaches you through one puzzle.  Milestone 4 (workbook B3, B10, B13, B14)
"""
from config import stream
from puzzles import count_tokens

# TODO M4.1: the coach's rules + persona + one example exchange.
#   Rules to include: never reveal the solution unless the student gives up; nudge with questions;
#   check proposed answers step by step; keep replies short.
#   This text never changes, so it goes FIRST in the system prompt (Workbook B10: caching order).
COACH_RULES = """
"""

# TODO M4.2: keyword tuple -> extra instruction, injected only on the turn it's needed (Workbook B13).
#   At least: hint / give up / "my answer is" (that one should ask the model to verify carefully).
TRIGGERS = {}


def system_prompt_for(puzzle, message):
    """Return (system prompt, injected?) = rules + the puzzle + any triggered instructions."""
    # TODO M4.3
    pass


def coach_reply(message, history, puzzle, model_label, effort):
    """Generator for gr.ChatInterface. (Workbook B14)
    1. build system + clean history + new message
    2. if effort == "auto": use "medium" when the student proposed an answer, else "none"
    3. stream the reply (yield the growing text)
    4. finally yield the reply + a small footer with tokens sent / received (Workbook B8)"""
    # TODO M4.4
    pass
