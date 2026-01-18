from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
import warnings


from tools import search_tool, wiki_tool, save_to_txt

load_dotenv()


# ----------- Schema -----------

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]



parser = PydanticOutputParser(pydantic_object=ResearchResponse)


# ----------- LLM (NO STREAMING) -----------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    streaming=False,
    disable_streaming=True   # 🚨 CRITICAL FIX
)


# ----------- Prompt -----------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a research assistant.

Answer the user query.
Use search or wikipedia tools if needed.

Return ONLY valid JSON in this format:
{format_instructions}
            """,
        ),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())


# ----------- Agent -----------

tools = [search_tool, wiki_tool]

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
)


# ----------- Run -----------

query = input("What can I help you research? ")

raw_response = agent_executor.invoke({"query": query})

output_text = raw_response["output"]

structured_response = parser.parse(output_text)

if "save" in query.lower():
    save_to_txt(structured_response.model_dump_json(indent=2))

warnings.filterwarnings(
    "ignore",
    message="Key 'title' is not supported in schema"
)

print("\nFinal structured response:\n")
print(structured_response)

