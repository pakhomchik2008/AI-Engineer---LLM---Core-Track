"""
debate.py - two models argue about a puzzle.                 Milestone 5 (workbook B11, E7)
"""
from config import ask

SOLVER = ("You are the Solver, a confident candidate in a quant interview. Solve the puzzle and defend "
          "your answer. If the Skeptic finds a real flaw, admit it and fix your answer. Max 120 words.")
SKEPTIC = ("You are the Skeptic, a sharp interviewer. Hunt for flaws in the Solver's reasoning. "
           "If the answer is right, say so and explain why. Max 120 words.")


def messages_for(me, puzzle, mine, theirs):
    """Messages for one bot ("solver" or "skeptic"). Its own lines are 'assistant',
    the other bot's are 'user'. The Solver speaks first each round.
    Every list you return must end with a 'user' message. Print the roles to check!"""
    # TODO M5.1
    pass


def run_debate(puzzle, solver_model, skeptic_model, rounds):
    """Generator: yield the growing markdown transcript after every line."""
    # TODO M5.2
    pass
