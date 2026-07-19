from pathlib import Path
import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.agents import initialize_agent, load_tools
from langchain.agents import AgentType


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(dotenv_path=BASE_DIR / ".env")


# Load Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)


# Load tools: SerpAPI search + math
tools = load_tools(
    ["serpapi", "llm-math"],
    llm=llm
)


# Initialize LangChain Agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    handle_parsing_errors=True
)


def run_agent(user_input: str) -> str:
    """
    Runs the LangChain agent and returns the final answer.
    """

    if not user_input.strip():
        return "Please enter a valid question."

    try:
        response = agent.invoke({"input": user_input})
        return response.get("output", "No output generated.")

    except Exception as error:
        return f"Error: {str(error)}"