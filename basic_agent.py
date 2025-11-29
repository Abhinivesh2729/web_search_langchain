from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent

apikey = ""

gemini_model = ChatGoogleGenerativeAI(
    model = "gemini-2.5-flash",
    api_key = apikey
)

def get_weather(city: str) -> str:
    """ This function is used to get weather for the given city, city name
        can be passed as parameter
    """
    return f"The {city} is always cold"

def get_user_location() -> str:
    "This function is used to get current city of the user it returns the city name as string"
    
    return "Perundhurai"

agent = create_agent(
    model = gemini_model,    
    tools = [get_weather, get_user_location]
)

user_prompt = {
    "messages": [
        {
            "role": "user",
            "content": "What is the weather in my location"
        }
    ]
}

print(agent.invoke(user_prompt)["messages"][-1].content)