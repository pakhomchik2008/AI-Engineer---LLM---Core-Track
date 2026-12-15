"""
config.py - keys, clients and the model menu.            Milestone 1 (uses workbook B2, B5, B7)
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

# TODO M1.1: build CLIENTS, a dict of provider name -> OpenAI client.
#   Only add a provider if its key is in .env. Always add "ollama". (Workbook B7)
CLIENTS = {}

# TODO M1.2: the menu. label shown in the UI -> (provider, model name, supports reasoning_effort?)
#   e.g. "GPT-6 Luna (OpenAI)": ("openai", "gpt-6-luna", True)
ALL_MODELS = {}

# Only offer models whose provider has a client.
MODELS = {label: spec for label, spec in ALL_MODELS.items() if spec[0] in CLIENTS}


def ask(label, messages, effort=None, **extra):
    """One non-streaming call. Returns the reply text. (Workbook B2)
    `extra` lets callers pass things like response_format=... straight through.
    Only send reasoning_effort if the model supports it and effort is given."""
    # TODO M1.3
    pass


def stream(label, messages, effort=None):
    """Streaming call. Yields the reply text SO FAR. (Workbook B5, E1, E2, E4)"""
    # TODO M1.4
    pass
