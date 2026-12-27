from tools import RAGSearchTool, VisitAndSaveWebpageTool

from smolagents import DuckDuckGoSearchTool, LiteLLMModel, ToolCallingAgent

# 1. Set up model
print("Chosen model: 'ollama'")

model = LiteLLMModel(
    model_id="ollama_chat/qwen4:35b-a3b",
    api_base="http://localhost:11434",  # default Ollama address
    num_ctx=8192,  # ollama default is 2048 which will often fail horribly. 8192 works for easy tasks, more is better.
)

# 2. Set up agent with tools from tools.py
agent = ToolCallingAgent(
    tools=[
        RAGSearchTool(top_k=3, min_score=0.45),
        DuckDuckGoSearchTool(max_results=2),
        VisitAndSaveWebpageTool(max_output_length=4000),
    ],
    model=model,
    verbosity_level=2,
)

# 3. Run the agent loop
# The instruction gets passed in as the 'self.task' parameter
if __name__ == "__main__":
    print(
        agent.run(
            "Check rag_search first. If no fresh data is found, search the web and visit a page to get live numbers: "
            "what are the top 5 largest semiconductor companies by market cap?",
            max_steps=10,
        )
    )
