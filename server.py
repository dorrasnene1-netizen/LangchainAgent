from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

from agent import run_agent


app = FastAPI(
    title="LangChain Agent API",
    description="A LangChain agent served with FastAPI",
    version="1.0"
)


class AgentRequest(BaseModel):
    input: str


@app.get("/")
def home():
    return {
        "message": "LangChain Agent API is running.",
        "endpoint": "/invoke"
    }


@app.post("/invoke")
def invoke_agent(request: AgentRequest):
    answer = run_agent(request.input)

    return {
        "input": request.input,
        "output": answer
    }


if __name__ == "__main__":
    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )