from operator import add
from typing import TypedDict, List, Annotated,Optional

from models import SectionPlan
from langchain_core.messages import AIMessage, AnyMessage

class GenerateBlogState(TypedDict, total=False):
    topic:str
    context:str
    index: int
    full_outline: List[str]
    parent_topic: str
    delay:int

class BlogAgentState(TypedDict,total=False):
    topic: str
    outline: List[str]
    research_needed:bool 
    research_queries:List[str]
    research_output:List[str]
    messages: Annotated[List[AnyMessage], add]
    sections:Annotated[List[str],add]
    final_blog:str
    section_plans: List[SectionPlan]