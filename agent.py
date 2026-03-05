import asyncio
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from models import OutlineOutput, ResearchNeeded, SectionPlan, ResearchPlan
from langchain_tavily import TavilySearch
from langgraph.types import Send
from state import GenerateBlogState, BlogAgentState
from langgraph.prebuilt import ToolNode
from langchain_mcp_adapters.client import MultiServerMCPClient

load_dotenv()


class BlogAgent:

    def __init__(self, model_id, **model_kwargs):
        self.writer_llm = ChatGroq(model=model_id, **model_kwargs)
        self.router_llm = ChatGroq(model=model_id, temperature=0)
        self.search_tool = TavilySearch(max_results=3)

    async def setup_mcp_tools(self):
        self.client = MultiServerMCPClient({
            "research_vault": {
                "command": "python",
                "args": ["mcp_server/file_locker_mcp.py"],
                "transport": "stdio",
            }
        })
        self.tools = await self.client.get_tools()
        self.writer_llm_with_mcp = self.writer_llm.bind_tools(self.tools)

    def _need_research(self, state: BlogAgentState) -> BlogAgentState:
        prompt = """
Analyze the topic: "{topic}"

Decide if this topic requires current data (post-2024), statistics, or specialized research.

If research is needed:
1. Set 'need_research' to True.
2. Provide 5-6 precise web-search queries.

If research is NOT needed:
1. Set 'need_research' to False.
2. Leave 'queries' empty.
""".format(topic=state['topic'])

        response = self.router_llm.with_structured_output(ResearchNeeded).invoke(
            [HumanMessage(content=prompt)]
        )

        if response.need_research:
            return {"research_needed": True, "research_queries": response.queries}
        return {"research_needed": False, "research_queries": []}

    def _generate_outline(self, state: BlogAgentState) -> BlogAgentState:
        prompt = """You are a professional content strategist.
Generate a cohesive blog outline for the topic: {topic}.
Rules:
    1. Provide a list of 5-10 catchy, non-overlapping headings.
    2. The flow must move from foundational concepts to advanced insights.
    3. Each heading must be a single string.
    4. Ensure the narrative concludes with a 'Key Takeaways' summary.

Strictly follow the structured output schema.""".format(topic=state['topic'])

        response = self.writer_llm.with_structured_output(OutlineOutput).invoke(
            [HumanMessage(content=prompt)]
        )
        return {"outline": response.outline}

    def route_condition(self, state: BlogAgentState):
        if state['research_needed']:
            return "do_research"
        return "continue"

    def do_research(self, state: BlogAgentState) -> BlogAgentState:
        """Performs Tavily search and stores raw results. MCP save is handled separately."""
        tavily_results = []
        for query in state['research_queries']:
            search_results = self.search_tool.invoke({"query": query})
            tavily_results.extend(search_results['results'])

        research_output = [result['content'] for result in tavily_results]
        search_context = "\n".join(research_output)

        prompt = f"""
RESEARCH TASK: {state['topic']}
FINDINGS:
{search_context}

Use the 'save_research' tool to store these findings in the vault.
After saving, confirm with a brief message.
"""
        response = self.writer_llm_with_mcp.invoke([HumanMessage(content=prompt)])

        return {
            "research_output": research_output,
            "messages": [response],
        }

    # FIX 1: Custom router replaces tools_condition to avoid routing to END
    def after_research_router(self, state: BlogAgentState):
        """Check if the last AI message has pending tool calls."""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "mcp_tools"
        return "generate_outline"

    # FIX 2: Dedicated MCP node that does NOT re-run research
    def after_mcp_router(self, state: BlogAgentState) -> str:
        """After MCP tool runs, always proceed to outline generation."""
        return "generate_outline"

    def _planner(self, state: BlogAgentState) -> BlogAgentState:
        research_context = "\n".join(state.get('research_output', []))

        prompt = f"""
You are a Content Architect.
Topic: {state['topic']}
Outline: {state['outline']}

Available Research: {research_context if research_context else "No external research. Use general knowledge."}

Task: Map specific facts or sub-points to each heading in the outline.
Ensure no two sections repeat the same information.

Strictly follow the structured output schema.
"""
        response = self.router_llm.with_structured_output(ResearchPlan).invoke(
            [HumanMessage(content=prompt)]
        )
        return {"section_plans": response.plans}

    def generate_blog_content(self, state: GenerateBlogState) -> BlogAgentState:
        prompt = f"""
You are writing one specific section of a blog titled '{state['parent_topic']}'.

SECTION HEADING: '{state['topic']}'
FULL CONTEXT/POINTS TO COVER:
{state['context']}

RULES:
1. Write in Markdown.
2. Start immediately with the content.
3. Do NOT include a section introduction like "In this part..." or "Now we will look at...".
4. Do NOT write a conclusion for the section.
"""
        response = self.writer_llm.invoke([HumanMessage(content=prompt)])
        return {"sections": [response.content]}

    def continue_generation(self, state: BlogAgentState):
        return [
            Send("generate_blog_content", {
                "index": i,
                "topic": plan.section_title,
                "context": "\n".join(plan.relevant_points),
                "full_outline": state['outline'],
                "parent_topic": state['topic'],
            })
            for i, plan in enumerate(state['section_plans'])
        ]

    def polish_blog(self, state: BlogAgentState) -> BlogAgentState:
        full_draft = "\n\n".join(state['sections'])

        prompt = f"""
You are a Senior Editor. Below is a draft blog post for '{state['topic']}'.

TASK:
1. Clean up transitions between sections so it reads as a single cohesive article.
2. Format the entire post in clean, professional Markdown (H1 for title, H2/H3 for sections).
3. Ensure there is no repetition between sections.
4. Fix any tone inconsistencies.

DRAFT:
{full_draft}
"""
        response = self.writer_llm.invoke([HumanMessage(content=prompt)])
        return {"final_blog": response.content}

    async def build_graph(self):
        builder = StateGraph(BlogAgentState)
        await self.setup_mcp_tools()

        # Nodes
        builder.add_node("need_research", self._need_research)
        builder.add_node("do_research", self.do_research)
        builder.add_node("generate_outline", self._generate_outline)
        builder.add_node("planner", self._planner)
        builder.add_node("generate_blog_content", self.generate_blog_content)
        builder.add_node("polish_blog", self.polish_blog)
        builder.add_node("mcp_tools", ToolNode(self.tools))

        # Edges
        builder.add_edge(START, "need_research")

        builder.add_conditional_edges(
            "need_research",
            self.route_condition,
            {"do_research": "do_research", "continue": "generate_outline"}
        )

        # FIX 3: Use custom router — never routes to END, no loop back to do_research
        builder.add_conditional_edges(
            "do_research",
            self.after_research_router,
            {"mcp_tools": "mcp_tools", "generate_outline": "generate_outline"}
        )

        # FIX 4: After MCP saves, go straight to outline (no loop)
        builder.add_conditional_edges(
            "mcp_tools",
            self.after_mcp_router,
            {"generate_outline": "generate_outline"}
        )

        builder.add_edge("generate_outline", "planner")
        builder.add_conditional_edges("planner", self.continue_generation, ["generate_blog_content"])
        builder.add_edge("generate_blog_content", "polish_blog")
        builder.add_edge("polish_blog", END)

        return builder.compile()


if __name__ == "__main__":
    async def main():
        agent = BlogAgent("meta-llama/llama-4-scout-17b-16e-instruct", temperature=0)
        blog_agent = await agent.build_graph()
        response = await blog_agent.ainvoke({"topic": "Khameni death and Iran war"})
        print(response['outline'])
        print(response['final_blog'])

    asyncio.run(main())