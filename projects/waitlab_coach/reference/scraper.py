"""
scraper.py - get readable text and links from a web page.

Topics: requests + BeautifulSoup scraping (W1 D1), collecting links (W1 D5).
Limits: pages rendered by JavaScript come back nearly empty (you'd need Selenium/Playwright).
"""
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"}


def fetch_page(url, max_chars=8_000):
    """Return (title + text, absolute links). Text is truncated to control tokens and cost."""
    response = requests.get(url, headers=HEADERS, timeout=20)
    response.raise_for_status()
    soup = BeautifulSoup(response.content, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else "No title"
    links = [urljoin(url, a.get("href")) for a in soup.find_all("a") if a.get("href")]
    text = ""
    if soup.body:
        for junk in soup.body(["script", "style", "img", "input", "nav", "footer"]):
            junk.decompose()
        text = soup.body.get_text(separator="\n", strip=True)
    return (title + "\n\n" + text)[:max_chars], links
