from langchain.tools import tool
import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
import os 
from dotenv import load_dotenv,find_dotenv
from rich import print

load_dotenv(find_dotenv())

tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns title , Urls and snippets."""
    results = tavily.search(query=query,max_results=5)
    out = []
    for r in results['results']:
        out.append(f"Title: {r['title']}\nURL: {r['url']}\nSnippet: {r['content'][:300]}\n")
    return "\n".join(out)

# print(web_search.invoke("what is the latest news of ai?"))

@tool
def scrape_url(url : str) -> str:
    """Srape and return the text content of a given URL for deeper reading."""
    try:
        response = requests.get(url,timeout=8,headers={'User-Agent': 'Mozilla/5.0'})
        soup = BeautifulSoup(response.content, 'html.parser')
        for tag in soup(['script','style','nav','footer']):
            tag.decompose()
        return soup.get_text(separator=' ',strip=True)[:3000]
    except Exception as e:
        return f"Could not scrape the URL: {e}"

# print(scrape_url.invoke("https://abcnews.com/Technology/wireStory/anthropic-delays-training-latest-ai-model-safety-concerns-138546414"))