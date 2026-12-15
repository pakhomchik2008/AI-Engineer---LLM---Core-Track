"""
debate.py - two different models argue about a puzzle.

Topics: several providers side by side (W2 D1), bot-vs-bot conversation where the roles
flip depending on whose turn it is (W2 D1), streaming a growing transcript (W2 D2).
"""
from config import ask

SOLVER = ("You are the Solver, a confident candidate in a quant interview. Solve the puzzle and defend "
          "your answer. If the Skeptic finds a real flaw, admit it and fix your answer. Max 120 words.")
SKEPTIC = ("You are the Skeptic, a sharp interviewer. Hunt for flaws in the Solver's reasoning. "
           "If the answer is right, say so and explain why. Max 120 words.")


def messages_for(me, puzzle, mine, theirs):
    """Build one bot's view: its own lines are 'assistant', the other bot's lines are 'user'."""
    system = (SOLVER if me == "solver" else SKEPTIC) + f"\n\nPuzzle: {puzzle['statement']}"
    messages = [{"role": "system", "content": system}]
    if me == "solver":
        messages.append({"role": "user", "content": "Please solve the puzzle."})
    # The Solver speaks first in every round.
    if me == "solver":
        for my_line, their_line in zip(mine, theirs):
            messages += [{"role": "assistant", "content": my_line}, {"role": "user", "content": their_line}]
    else:
        for their_line, my_line in zip(theirs, mine):
            messages += [{"role": "user", "content": their_line}, {"role": "assistant", "content": my_line}]
    if me == "skeptic":
        messages.append({"role": "user", "content": theirs[-1]})  # the Solver's latest line
    return messages


def run_debate(puzzle, solver_model, skeptic_model, rounds):
    solver_lines, skeptic_lines = [], []
    transcript = f"### {puzzle['title']}\n{puzzle['statement']}\n"
    yield transcript
    for _ in range(int(rounds)):
        line = ask(solver_model, messages_for("solver", puzzle, solver_lines, skeptic_lines))
        solver_lines.append(line)
        transcript += f"\n**Solver ({solver_model}):** {line}\n"
        yield transcript
        line = ask(skeptic_model, messages_for("skeptic", puzzle, skeptic_lines, solver_lines))
        skeptic_lines.append(line)
        transcript += f"\n**Skeptic ({skeptic_model}):** {line}\n"
        yield transcript
