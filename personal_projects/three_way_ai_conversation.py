"""
Project: Three-Way AI Conversation (Alex, Blake, Charlie)

Overall description
-------------------
A small experiment where three different LLMs talk to each other in one
conversation, each playing a character with its own personality:

    - Alex    (OpenAI GPT)       - aggressive, always thinks he is right
    - Blake   (Anthropic Claude) - states facts in a logical way
    - Charlie (Google Gemini)    - looks for common ground between the other two

All three providers are called through the OpenAI Python client (Anthropic and
Gemini expose OpenAI-compatible endpoints), so the call_* functions look almost
identical. Each bot gets its own system prompt plus a user prompt that contains
its name, the other participants and the conversation so far, and it returns
only its next message. A loop makes the bots take turns for a few rounds.

Part of: LLM Engineering, Week 2 (working with several model providers).
Status: work in progress.
"""

# %%
import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display

load_dotenv(override=True)

openai_api_key = os.getenv("OPENAI_API_KEY")
anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
google_api_key = os.getenv("GOOGLE_API_KEY")

openai = OpenAI(api_key=openai_api_key)

anthropic = OpenAI(
    api_key=anthropic_api_key,
    base_url="https://api.anthropic.com/v1/"
)

gemini = OpenAI(
    api_key=google_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

gpt_model = "gpt-6-luna"
claude_model = "claude-sonnet-5-5"
gemini_model = "gemini-3.1-flash-lite"

conversation = ''
system_prompts = {
    "alex": "You are Alex, a chatbot who is very aggressive and always thinks you are right. You are in a conversation with Blake and Charlie.",

    "blake": "You are Blake, a chatbot who states facts in a logical way. You are in a conversation with Alex and Charlie.",

    "charlie": "You are Charlie, a chatbot who tries to find common ground with both Alex and Blake. You are in a conversation with Alex and Blake."
}

user_prompts = """
You are {name}, in conversation with {other_name}.

The conversation so far is as follows:
{conversation}

Respond with what you would like to say next, as {name}.
Return only your message, without your name.
{instruction}
"""


def call_gpt(instruction=""):
    name = "alex"
    other_name = "blake and charlie"

    text = user_prompts.format(
        name=name,
        other_name=other_name,
        conversation=conversation,
        instruction=instruction
    )

    messages = [
        {"role": "system", "content": system_prompts[name]},
        {"role": "user", "content": text}
    ]

    response = openai.chat.completions.create(
        model=gpt_model,
        reasoning_effort="low",
        messages=messages
    )

    return response.choices[0].message.content


def call_claude(instruction=""):
    name = "blake"
    other_name = "alex and charlie"

    text = user_prompts.format(
        name=name,
        other_name=other_name,
        conversation=conversation,
        instruction=instruction
    )

    messages = [
        {"role": "system", "content": system_prompts[name]},
        {"role": "user", "content": text}
    ]

    response = anthropic.chat.completions.create(
        model=claude_model,
        messages=messages
    )

    return response.choices[0].message.content


def call_gemini(instruction=""):
    name = "charlie"
    other_name = "alex and blake"

    text = user_prompts.format(
        name=name,
        other_name=other_name,
        conversation=conversation,
        instruction=instruction
    )

    messages = [
        {"role": "system", "content": system_prompts[name]},
        {"role": "user", "content": text}
    ]

    response = gemini.chat.completions.create(
        model=gemini_model,
        messages=messages
    )

    return response.choices[0].message.content


# %%
gpt_messages = ["Hi there stupid boys"]
claude_messages = ["Hi we are not yet stupid"]
gemini_messages = ["Hi please calm down Alex"]

for i in range(3):
    gpt_next = call_gpt()
    display(Markdown(f"### GPT:\n{gpt_next}\n"))
    gpt_messages.append(gpt_next)

    claude_next = call_claude()
    display(Markdown(f"### Claude:\n{claude_next}\n"))
    claude_messages.append(claude_next)

    gemini_next = call_gemini()
    display(Markdown(f"### Gemini:\n{gemini_next}\n"))
    gemini_messages.append(gemini_next)
