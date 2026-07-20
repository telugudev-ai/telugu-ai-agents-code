"""
Chapter 01: Simple AI Agent Pattern (NVIDIA Nemotron Powered)
Book: AI Agent Architecture (Telugu Edition)
Organization: telugudev-ai
"""

import os
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# Load API keys (expects NVIDIA_API_KEY in .env)
# Using find_dotenv() or loading from the project root.
# load_dotenv() will climb parent directories automatically to find the .env file.
load_dotenv()

# 1. Define Structured Output Schema
class AgentResponse(BaseModel):
    thought_process: str = Field(description="Step-by-step reasoning of the agent")
    final_answer: str = Field(description="Clear, direct response to the user")

# 2. Define System & User Prompts
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an autonomous AI Agent powered by NVIDIA Nemotron. Analyze the request logically and provide structured output."),
    ("user", "{user_input}")
])

# 3. Initialize NVIDIA Nemotron Chat Model
llm = ChatNVIDIA(model="nvidia/nemotron-3-super-120b-a12b", temperature=0)
agent_chain = prompt | llm.with_structured_output(AgentResponse)

def run_agent(query: str):
    print(f"\n[User Query]: {query}")
    print("-" * 50)
    
    try:
        response = agent_chain.invoke({"user_input": query})
        print(f"[Thought Process]: {response.thought_process}")
        print(f"[Final Answer]: {response.final_answer}")
    except Exception as e:
        print(f"ఏజెంట్ రన్ చేయడం విఫలమైంది (Agent execution failed): {e}")

if __name__ == "__main__":
    test_query = "What is the key difference between a traditional deterministic function and an Autonomous AI Agent?"
    run_agent(test_query)
