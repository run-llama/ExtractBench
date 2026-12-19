"""Intermediate text passed from LlamaParse to extraction providers."""

from typing import Literal

from pydantic import BaseModel, Field


class PageIR(BaseModel):
    """Intermediate representation of a single page."""

    page_index: int = Field(ge=0, description="0-indexed page number")
    markdown: str = Field(description="Markdown content of the page")


class ParseOutput(BaseModel):
    """Page text and job metadata for a two-stage extraction."""

    task_type: Literal["parse"] = Field(default="parse", frozen=True, description="Task type discriminator")
    example_id: str = Field(description="Unique identifier for the example")
    pipeline_name: str = Field(description="Name of the pipeline that produced this output")
    pages: list[PageIR] = Field(default_factory=list, description="List of parsed pages")
    markdown: str = Field(description="Markdown content of the entire document")
    job_id: str | None = Field(default=None, description="Optional job ID from the provider (e.g., LlamaParse job ID)")
