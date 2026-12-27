from rag_setup import save_to_rag, search_rag

from smolagents import Tool, VisitWebpageTool


# Visit webpage (wraps smolagents VisitWebpageTool) and save its text to RAG
class VisitAndSaveWebpageTool(Tool):
    name = "visit_webpage"
    description = (
        "Visits a webpage at the given URL, returns its live content, and saves it into the RAG cache for 24 hours."
    )
    inputs = {
        "url": {
            "type": "string",
            "description": "The URL of the webpage to visit.",
        }
    }
    output_type = "string"

    def __init__(self, max_output_length: int = 4000):
        super().__init__()
        self.visitor = VisitWebpageTool(max_output_length=max_output_length)

    def forward(self, url: str) -> str:
        content = self.visitor.forward(url)
        if not content.startswith(("Error ", "The request timed out", "An unexpected error")):
            save_to_rag(url, content)
        return content


# Search the 24-hour RAG cache
class RAGSearchTool(Tool):
    name = "rag_search"
    description = (
        "Searches the local RAG cache for fresh webpage data saved in the last 24 hours. "
        "Always check this tool first before searching the web."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query to look up in the RAG cache.",
        }
    }
    output_type = "string"

    def __init__(self, top_k: int = 3, min_score: float = 0.45):
        super().__init__()
        self.top_k = top_k
        self.min_score = min_score

    def forward(self, query: str) -> str:
        results = search_rag(query=query, top_k=self.top_k, min_score=self.min_score)

        if not results:
            return "No fresh data found in RAG cache. Use web_search and visit_webpage to fetch live data."

        formatted = []
        for hit in results:
            formatted.append(f"[score={hit['score']:.2f}] ({hit['url']})\n{hit['text']}")
        return "\n\n---\n\n".join(formatted)
