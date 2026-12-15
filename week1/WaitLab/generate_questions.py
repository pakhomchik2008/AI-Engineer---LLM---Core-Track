import os
from dotenv import load_dotenv
from scraper import fetch_website_contents
from IPython.display import Markdown, display
from openai import OpenAI
import requests


load_dotenv(override=True)
api_key = os.getenv('OPENAI_API_KEY')
anthropic_api_key = os.getenv('ANTHROPIC_API_KEY')

if not anthropic_api_key:
    print("No API key was found - please head over to the troubleshooting notebook in this folder to identify & fix!")
elif not anthropic_api_key.startswith("sk-ant-"):
    print("An API key was found, but it doesn't start sk-ant-; please check you're using the right key - see troubleshooting notebook")
elif anthropic_api_key.strip() != anthropic_api_key:
    print("An API key was found, but it looks like it might have space or tab characters at the start or end - please remove them - see troubleshooting notebook")
else:
    print("API key found and looks good so far!")
    
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
}

def fetch_questions(url,limit=100):
    response = requests.get(url,headers=headers)
    soup = BeautifulSoup(response.content, "html.parser")  #parse the html content
    title = soup.title.string if soup.title else "No title found"
    if soup.body:
        for irrelevant in soup.body(["script", "style", "img", "input"]):
            irrelevant.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    else:
        text = ""
    text = (title + "\n\n" + text)[:2_000]
    questions = soup.find_all('div',class_='question')  #find all the questions
    return text,questions[:limit]

def summarize(url):
    website = fetch_website_contents(url)
    response = openai.chat.completions.create(
        model = "gpt-6-luna",
        reasoning_effort = "none",
        messages = messages_for(website)
    )
    return response.choices[0].message.content

def main():
    """Main entry point for testing."""
    url = input("Enter a URL to fetch questions from: ")
    print("\nFetching and summarizing...\n")
    summary = summarize(url)
    print(summary)


if __name__ == "__main__":
    main()
    questions = fetch_questions(url)
    print(len(questions))
    print(questions[0])




fetch_questions("https://brainstellar.com")
