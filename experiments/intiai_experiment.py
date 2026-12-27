from smolagents import (
    CodeAgent,
    InferenceClientModel,
    LiteLLMModel,
    OpenAIModel,
    ToolCallingAgent,
    TransformersModel,
    tool,
)
import requests


print(f"Chose model: 'ollama'")


model = LiteLLMModel(
    model_id="ollama_chat/qwen4:35b-a3b",
    api_base="http://localhost:11434",  # default Ollama address
    num_ctx=8192,  # ollama default is 2048 which will often fail horribly. 8192 works for easy tasks, more is better. Check https://huggingface.co/spaces/NyxKrage/LLM-Model-VRAM-Calculator to calculate how much VRAM this will need for the selected model.
)

@tool
def get_weather(location: str, celsius: bool | None = False) -> str:
    """
    Get the current weather at a given location.
    Args:
        location: the city name, for example "Paris"
        celsius: whether to return the temperature in Celsius (default is Fahrenheit)
    """
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": location, "count": 1},
        timeout=10,
    ).json()
    if not geo.get("results"):
        return f"Could not find a location named '{location}'."
    place = geo["results"][0]
    current = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": place["latitude"],
            "longitude": place["longitude"],
            "current": "temperature_2m,precipitation,wind_speed_10m",
            "temperature_unit": "celsius" if celsius else "fahrenheit",
        },
        timeout=10,
    ).json()["current"]
    unit = "°C" if celsius else "°F"
    return (
        f"{place['name']}: {current['temperature_2m']}{unit}, "
        f"precipitation {current['precipitation']} mm, wind {current['wind_speed_10m']} km/h"
    )
    
# ToolCallingAgent makes one tool call per turn. It calls a tool, sees the result, and then decides on the next call.
agent = ToolCallingAgent(tools=[get_weather], model=model, verbosity_level=2)

print("ToolCallingAgent:", agent.run("What's the weather like in Japan?"))

# CodeAgent writes a short Python program. That program can call several tools, use loops or if statements, and do math on the results, all in one turn.
agent = CodeAgent(tools=[get_weather], model=model, verbosity_level=2, stream_outputs=True)

print("CodeAgent:", agent.run("What's the weather like in Japan?"))


# CodeAgent is useful when the task needs logic between tool calls. For example, "get the weather for every city in this list and tell me which is warmest" is easier with code, because the model can loop over the list and compare the results. For a single lookup like "what's the weather in Paris," one tool call is enough, so ToolCallingAgent is simpler and cheaper.
# steps, time, input/output token are tracked in output created in monitoring.py