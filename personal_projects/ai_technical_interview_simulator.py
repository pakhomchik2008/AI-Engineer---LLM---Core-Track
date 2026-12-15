"""
Project: AI Technical Interview Simulator

Overall description
-------------------
A chatbot that runs a mock technical interview. The candidate fills in a form
(name, interview role, difficulty, interviewer personality and skills) and then
chats with an LLM that plays the interviewer.

How it works:
    - The interviewer asks one technical question at a time, evaluates the
      answers and asks follow-up questions without revealing the correct answer.
    - Keywords in the candidate's message change the interviewer's behaviour:
      "start", "hint", "harder", "easier", "feedback" and "finish".
    - After each reply a second LLM call (an evaluator prompt) reads the whole
      conversation and returns a score from 0 to 100, shown in the UI.
    - Replies are streamed, and the interface is built with Gradio.

Part of: LLM Engineering, Week 2, Day 3 (chat interfaces with Gradio).
Status: work in progress.
"""

# %%
import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr

load_dotenv(override=True)
openai = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# %%
model = 'gpt-6-luna'

system_message = '''
u are a techniical interviewer

candidate name: {name}
interview_role: {interview_role}
difficulty: {difficulty}
interview personality {personality}
skills: {skills}

Ask one technical question at a time.
Evaluate the candidate's answers.
Ask follow-up questions based on their responses.
Do not reveal the correct answer immediately.
Adapt your questions to the candidate's skills and difficulty.

update score based on the candidate's answers.

'''
def evaluate_score(history):

    evaluator_system_prompt = '''
    You are a technical interview evaluator.
    Evaluate the candidate's answers bas|ed on the conversation history.
    Return only an integer between 0 and 100.
    Do not include any explanation or additional text.
    Example: 85
    '''
    messages = [{"role": "system", "content": evaluator_system_prompt}] + history
    response = openai.chat.completions.create(model=model, messages=messages)
    reply = response.choices[0].message.content
    return int(reply.strip())
    
def stream_chat(message,name,interview_role,difficulty,personality,skills,history,score):
    score = score or 0
    history = history or []
    relevant_system_message = system_message.format(name=name, interview_role=interview_role, difficulty=difficulty, personality=personality, skills=skills)

    if 'start' in message.lower().strip():
        relevant_system_message += '\nStart interview'
    elif 'hint' in message.lower().strip():
        relevant_system_message += '\nGive a small hint'
    elif 'harder' in message.lower().strip():
        relevant_system_message += '\n increase the difficulty of the questions'
    elif 'easier' in message.lower().strip():
        relevant_system_message += '\n decrease the difficulty of the questions'
    elif 'feedback' in message.lower().strip():
        relevant_system_message += '\n evaluate previous answers'
    elif 'finish' in message.lower().strip():
        relevant_system_message += '\n finish the interview and give a score'
    messages = (
    [{"role": "system", "content": relevant_system_message}]
    + history
    + [{"role": "user", "content": message}]
)
    response = openai.chat.completions.create(model=model, messages=messages,stream=True)

    reply = ''
    history.append({'role':'user', 'content':message})
    history.append({'role':'assistant', 'content':''})
    for chunk in response:
        reply += chunk.choices[0].delta.content or ''
        history[-1].update(content=reply)
        yield history,history,score,score
    score = evaluate_score(history)
    yield history,history,score,score


# %%
name_input = gr.Textbox(label="Name")
interview_role_input = gr.Dropdown(label="Interview Role", choices=["Software Engineer", "Data Scientist", "Product Manager", "UX Designer", "Other"])
difficulty_input = gr.Dropdown(label="Difficulty", choices=["Easy", "Medium", "Hard"])
personality_input = gr.Dropdown(label="Personality", choices=["Friendly", "Professional", "Formal", "Other"])
skills_input = gr.Dropdown(label="Skills",choices=["Python", "SQL", "Tableau", "Power BI", "Excel", "Other"],multiselect=True)
message_input = gr.Textbox(label="Message")
message_output = gr.Chatbot(label="Message Output",type="messages")
history = gr.State([])

score_output = gr.Number(label="Score")


view = gr.Interface(
    fn=stream_chat, 
    inputs=[message_input, name_input, interview_role_input, difficulty_input, personality_input, skills_input, history],
    outputs=[message_output,history,score_output],
    examples=[
    ["Start interview", "John", "Software Engineer",
     "Easy", "Friendly", ["Python", "SQL"]],

    ["Start interview", "Jane", "Data Scientist",
     "Medium", "Professional", ["Python", "SQL"]]
])
view.launch()
