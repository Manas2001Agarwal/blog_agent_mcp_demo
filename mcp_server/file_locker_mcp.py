from fastmcp import FastMCP
import json
import os

mcp = FastMCP("ResearchVault")
DB_FILE = "research_db.json"

@mcp.tool()
def save_research(topic: str, content: str) -> str:
    """Saves a research snippet for a specific topic to the local vault."""
    data = {}
    if os.path.exists(DB_FILE):
        with open(DB_FILE, "r") as f:
            data = json.load(f)
    
    if topic not in data:
        data[topic] = []
    data[topic].append(content)
    
    with open(DB_FILE, "w") as f:
        json.dump(data, f)
    return f"Successfully saved research for {topic}."

@mcp.resource("vault://topics")
def get_saved_topics() -> list:
    """Returns a list of all topics currently in the research vault."""
    if not os.path.exists(DB_FILE):
        return []
    with open(DB_FILE, "r") as f:
        return list(json.load(f).keys())

if __name__ == "__main__":
    mcp.run()