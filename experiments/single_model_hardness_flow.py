from smolagents import (
    CodeAgent,
    LiteLLMModel,
    ToolCallingAgent,
    DuckDuckGoSearchTool,
)

# 1. Set up model

print(f"Chosen model: 'ollama'")


model = LiteLLMModel(
    model_id="ollama_chat/qwen4:35b-a3b",
    api_base="http://localhost:11434",  # default Ollama address
    num_ctx=8192,  # ollama default is 2048 which will often fail horribly. 8192 works for easy tasks, more is better. Check https://huggingface.co/spaces/NyxKrage/LLM-Model-VRAM-Calculator to calculate how much VRAM this will need for the selected model.
)


# 2. Set up tool
search_tool = DuckDuckGoSearchTool(max_results=2)

# 3. Agent starts the run loop
agent = ToolCallingAgent(tools=[search_tool], model=model, verbosity_level=2)
print(agent.run("what are the top 5 largest semiconductor companies by market cap", max_steps=10))
# 3.1 Hardness builds input for LLM
# 3.2 LLM replies with a tool call
# 3.3 Hardness executes the tool 
# 3.4 Each step result is saved in memory.py
# 3.5 The gate that decides whether to loop again or be final 
# 
# 
# 
# 