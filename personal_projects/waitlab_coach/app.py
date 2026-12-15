"""
app.py - WaitLab Coach UI.                                   Milestone 6 (workbook B6, B15)
Run from the repo root:  uv run python personal_projects/waitlab_coach/app.py
"""
import os
import gradio as gr
from config import MODELS
from puzzles import STARTER_PUZZLES, extract_puzzles
from coach import coach_reply
from debate import run_debate

PUZZLES = {p["title"]: p for p in STARTER_PUZZLES}
MODEL_NAMES = list(MODELS)

# TODO M6.1: start with ONE screen: a gr.ChatInterface whose fn calls coach_reply for a fixed puzzle.
#            Launch it and chat. Only then add the rest.
# TODO M6.2: add additional_inputs=[puzzle dropdown, model dropdown, effort radio].
#            Remember: extra inputs arrive AFTER (message, history).
# TODO M6.3: add a Debate screen (gr.Interface with puzzle, two model dropdowns, a rounds slider -> Markdown).
# TODO M6.4: add a Load puzzles screen. To show several screens and share dropdowns you'll need
#            gr.Blocks + gr.Tab (Week 2 Day 4 material; look up "gradio blocks tabs").
# TODO M6.5: launch with inbrowser=True, and auth from APP_USER / APP_PASSWORD in .env if set.
