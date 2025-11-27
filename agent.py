from utils.env_helper import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
import requests
from pydantic import BaseModel

#load env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")


#model config
model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key=api_key
)

#data class
class LLMresponse(BaseModel):
    title: str
    description: str
    confidence: str

#tools

@tool
def web_search(query: str) -> str:
    """Search the web and return raw HTML for the LLM to parse."""
    print("Web search called")
    query = query.replace(" ", "+")
    resp = requests.get(
        f"https://duckduckgo.com/html/?q={query}",
        headers={"User-Agent": "Mozilla/5.0"}
    )
    if resp.status_code != 200:
        return f"Web search failed with status {resp.status_code}"
    return resp.text

#agent 

system_prompt = """
You are a factual assistant with access to a `web_search` tool that retrieves real-time information from the public web. 
Use your own knowledge whenever possible. 
If the user asks for information that:

• requires real-time data,  
• requires up-to-date facts,  
• needs verification,  
• or you are unsure about the answer,

then you MUST call the `web_search` tool with the user’s query.  

Do not guess or provide outdated information.  
Always prefer tool usage over uncertain responses.  
Return the final answer clearly and concisely after processing the tool result.

"""

agent = create_agent(
    model = model,
    tools = [web_search],
    system_prompt = system_prompt,
    response_format = ToolStrategy(LLMresponse)
)

response = agent.invoke({
    "messages":[
        {
            "role": "user",
            "content": "i want to know about mr abhinivesh s who is a founder from tamilnadu and in software development"
        }
    ]
})

print(response["messages"][-1].content)

