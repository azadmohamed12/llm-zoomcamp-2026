import os
from dotenv import load_dotenv
from groq import Groq
from gitsource import GithubRepositoryDataReader, chunk_documents
from minsearch import Index
from toyaikit.tools import Tools
from toyaikit.llm import OpenAIChatCompletionsClient
from toyaikit.chat.runners import OpenAIChatCompletionsRunner

load_dotenv()

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)
files = reader.read()
documents = [f.parse() for f in files]

chunks = chunk_documents(documents, size=2000, step=1000)

index = Index(text_fields=["content"], keyword_fields=["filename"])
index.fit(chunks)

search_call_count = 0


def search(query: str) -> list:
    """
    Search the course lesson chunks for content relevant to the query.

    Args:
        query: The search query string (keywords related to what you want to find).

    Returns:
        A list of matching chunk dictionaries, each with filename and content.
    """
    global search_call_count
    search_call_count += 1
    return index.search(query, num_results=5)


tools = Tools()
tools.add_tool(search)

llm_client = OpenAIChatCompletionsClient(
    model="llama-3.3-70b-versatile",
    client=groq_client,
)

developer_prompt = (
    "You're a course teaching assistant. Answer the student's question "
    "using the search tool. Make multiple searches with different keywords "
    "before answering."
)

runner = OpenAIChatCompletionsRunner(
    tools=tools,
    developer_prompt=developer_prompt,
    llm_client=llm_client,
)

question = "How does the agentic loop work, and how is it different from plain RAG?"
result = runner.loop(prompt=question)

print("ANSWER:", result.last_message)
print("SEARCH WAS CALLED THIS MANY TIMES:", search_call_count)