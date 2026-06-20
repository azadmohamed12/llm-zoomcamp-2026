import os
from dotenv import load_dotenv
from groq import Groq
from gitsource import GithubRepositoryDataReader
from minsearch import Index
from rag_helper import RAGBase

load_dotenv()

client = Groq(api_key=os.environ["GROQ_API_KEY"])

reader = GithubRepositoryDataReader(
    repo_owner="DataTalksClub",
    repo_name="llm-zoomcamp",
    commit_id="8c1834d",
    allowed_extensions={"md"},
    filename_filter=lambda path: "/lessons/" in path,
)
files = reader.read()
documents = [f.parse() for f in files]

index = Index(text_fields=["content"], keyword_fields=["filename"])
index.fit(documents)


class LessonRAG(RAGBase):
    def search(self, query, num_results=5):
        return self.index.search(query, num_results=num_results)

    def build_context(self, search_results):
        lines = []
        for doc in search_results:
            lines.append("FILE: " + doc["filename"])
            lines.append(doc["content"])
            lines.append("")
        return "\n".join(lines).strip()

    def llm(self, prompt):
        messages = [
            {"role": "system", "content": self.instructions},
            {"role": "user", "content": prompt},
        ]
        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=messages,
        )
        return response

    def rag(self, query):
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        response = self.llm(prompt)
        answer = response.choices[0].message.content
        usage = response.usage
        return answer, usage, response


custom_prompt_template = """
Use the CONTEXT below to answer the QUESTION at the end.
Answer directly and completely based on the context. Do not ask the user for more information.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:
""".strip()

rag = LessonRAG(
    index=index,
    llm_client=client,
    model="llama-3.3-70b-versatile",
    prompt_template=custom_prompt_template,
)

query = "How does the agentic loop keep calling the model until it stops?"

search_results = rag.search(query)
prompt = rag.build_prompt(query, search_results)
print("---PROMPT START---")
print(prompt[:1000])
print("---PROMPT END (showing first 1000 chars)---")

answer, usage, response = rag.rag(query)

print("ANSWER:", answer)
print("INPUT TOKENS:", usage.prompt_tokens)
print("OUTPUT TOKENS:", usage.completion_tokens)
print("FINISH REASON:", response.choices[0].finish_reason)