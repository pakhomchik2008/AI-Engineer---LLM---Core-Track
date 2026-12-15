"""
coach.py - the chatbot that coaches you through one puzzle.

Topics: system prompt with rules + one-shot example (W1 D1, W2 D3), statelessness: we resend the
whole history every turn (W1 D4, W2 D3), dynamic context injection (W2 D3), reasoning_effort
(W2 D1), streaming with yield (W1 D5, W2 D2), prompt caching order (W2 D1), tokens (W1 D4).
"""
from config import stream
from puzzles import count_tokens

# Static rules go FIRST and never change. Identical prefixes are what prompt caching reuses,
# so the expensive part of every call stays cacheable. Variable things (the puzzle, the chat) go after.
COACH_RULES = """
You are WaitLab Coach, a friendly but demanding interview-puzzle coach.
Rules:
- Never reveal the full solution unless the student explicitly gives up or asks for the solution.
- Ask the student how they would start, and nudge them with questions.
- When the student proposes an answer, check it carefully step by step, then say clearly if it is right.
- Keep replies short: 2 to 6 sentences, in markdown.

Example:
Student: I have no idea where to start with the light-switch puzzle.
Coach: Good puzzle to be stuck on! A bulb can tell you more than just on or off. What else changes about a bulb that's been on for a while?
"""

# Keyword -> extra instruction, added only on the turn it's needed (dynamic context injection).
TRIGGERS = {
    ("hint", "stuck", "help"): "The student wants a hint: give exactly ONE small hint, not the answer.",
    ("give up", "solution", "tell me the answer"): "The student gives up: now explain the full solution step by step.",
    ("my answer", "answer is", "i think it's", "i think it is"): "The student is proposing an answer: verify it rigorously before you reply.",
}


def system_prompt_for(puzzle, message):
    prompt = COACH_RULES + f"\nToday's puzzle: {puzzle['title']}\n{puzzle['statement']}\n"
    extra = [instruction for words, instruction in TRIGGERS.items()
             if any(w in message.lower() for w in words)]
    return prompt + "\n".join(extra), bool(extra)


def coach_reply(message, history, puzzle, model_label, effort):
    """Gradio ChatInterface callback body. Yields the growing reply."""
    system, injected = system_prompt_for(puzzle, message)
    # The model remembers nothing: rebuild system + full history + new message every time.
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": message}]

    # Checking an answer is hard -> spend more thinking. Chatting is easy -> stay fast and cheap.
    if effort == "auto":
        effort = "medium" if "verify" in system else "none"

    reply = ""
    for reply in stream(model_label, messages, effort):
        yield reply
    sent = sum(count_tokens(m["content"]) for m in messages)
    note = " Extra context was injected for this turn." if injected else ""
    yield reply + (f"\n\n<sub>About {sent:,} tokens sent, {count_tokens(reply):,} received, "
                   f"{len(history) // 2 + 1} turns resent.{note}</sub>")
