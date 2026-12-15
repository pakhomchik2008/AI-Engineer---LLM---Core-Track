"""
scraper.py - readable text and links from a web page.        Milestone 2 (W1 D1, W1 D5)
"""
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"}


def fetch_page(url, max_chars=8_000):
    """Return (title + text truncated to max_chars, list of ABSOLUTE links).
    Start from LLM-Core-Track/week1/scraper.py, but merge both functions into one and use urljoin for links."""
    # TODO M2
    pass
