from pydantic import BaseModel, Field
from typing import List,Optional


class OutlineOutput(BaseModel):
    outline: List[str] = Field(
        description="A list of 5-10 unique, sequential section headings for the blog post.",
        min_length=5,
        max_length=10
    )

class ResearchNeeded(BaseModel):
    need_research: bool = Field(description="boolean value that dictates whether Tavilly API search required or not", default=False)
    queries: Optional[List[str]] = Field(description="Research queries that will help with refined research output from Tavilly API")

class SectionPlan(BaseModel):
    section_title: str
    relevant_points: List[str] = Field(description="Bullet points of data or sub-topics for this section")

class ResearchPlan(BaseModel):
    plans: List[SectionPlan]
