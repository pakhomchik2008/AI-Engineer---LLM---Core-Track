"""
Project: Technical Question Explainer (Week 1 Exercise)

Overall description
-------------------
A small tool that takes a technical question (for example "find the bug in this
Python code") and answers it with an explanation. It is meant to be something
to use myself during the course.

How it works:
    - The question is sent to an OpenAI model (gpt-4o-mini) through the OpenAI
      Python client.
    - The answer is streamed, and the notebook display is updated chunk by
      chunk as Markdown, so the explanation appears while it is being written.
    - The example question asks the model to find and fix a bug in a snippet
      that divides by zero.

Part of: LLM Engineering, Week 1 end-of-week exercise (OpenAI API and Ollama).
Status: work in progress. The OpenAI part works; the second part, answering
the same question with a local Llama 3.2 model through Ollama, is not done yet.
"""

# %%
import os
from dotenv import load_dotenv
from openai import OpenAI
from IPython.display import Markdown, display

# %%
# constants

MODEL_GPT = 'gpt-4o-mini'
MODEL_LLAMA = 'llama3.2'

# %%
load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')
openai = OpenAI(api_key=api_key)
if not api_key:
    print("No API key was found - please head over to the troubleshooting notebook in this folder to identify & fix!")
elif not api_key.startswith("sk-proj-"):
    print("An API key was found, but it doesn't start sk-proj-; please check you're using the right key - see troubleshooting notebook")
elif api_key.strip() != api_key:
    print("An API key was found, but it looks like it might have space or tab characters at the start or end - please remove them - see troubleshooting notebook")
else:
    print("API key found and looks good so far!")

# %%
code = """
x = 10
y = 0
print(x / y)
"""

question = f"""
Find the bug in this Python code and explain how to fix it:

{code}
"""

# %%
# Get gpt-4o-mini to answer, with streaming
def stream_response(question):
    stream = openai.chat.completions.create(
        model = 'gpt-4o-mini',
        messages=[
            {"role":"user","content":question}],stream=True)
    response = ""
    display_handle = display(Markdown(""), display_id=True)
    for chunk in stream:
        response += chunk.choices[0].delta.content or ''
        display_handle.update(Markdown(response))
    return response

# %%
stream_response(question)

# %%
# Get Llama 3.2 to answer (TODO)
