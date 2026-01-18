from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from datetime import datetime


# ----------- Save Tool (MANUAL CALL) -----------

def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    formatted_text = (
        f"--- Research Output ---\n"
        f"Timestamp: {timestamp}\n\n"
        f"{data}\n\n"
    )

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Saved to {filename}"


# ----------- Search Tool -----------

search = DuckDuckGoSearchRun()

search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for information about a topic.",
)


# ----------- Wikipedia Tool -----------

wiki_api = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=500,
)

wiki_tool = WikipediaQueryRun(
    api_wrapper=wiki_api,
)
