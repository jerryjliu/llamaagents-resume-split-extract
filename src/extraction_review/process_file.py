import asyncio
import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import EXTRACTED_DATA_COLLECTION, ExtractConfig, SplitConfig, get_extraction_schema

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    """Input event to process a resume book PDF."""

    file_id: str
    file_hash: str | None = None


class Status(Event):
    """Progress status event streamed to the client."""

    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    """Emitted after the split job is created."""

    pass


class ResumeSegmentEvent(Event):
    """Emitted for each resume segment to extract."""

    pages: list[int]
    segment_index: int


class ExtractedResumeEvent(Event):
    """Emitted after a resume is extracted."""

    data: ExtractedData
    segment_index: int


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]
    segment_index: int


class WorkflowState(BaseModel):
    """State for tracking the resume book processing."""

    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    total_resumes: int = 0
    extracted_count: int = 0
    saved_ids: list[str] = []


class ProcessFileWorkflow(Workflow):
    """Split a resume book into individual resumes and extract structured data from each."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Split Settings",
                description="Categories for splitting the resume book into individual resumes",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Upload the resume book and start the split job."""
        file_id = event.file_id
        logger.info(f"Processing resume book {file_id}")

        # Get file metadata
        files = await llama_cloud_client.files.query(filter=Filter(file_ids=[file_id]))
        file_metadata = files.items[0]
        filename = file_metadata.name
        file_hash = event.file_hash or file_metadata.external_file_id

        ctx.write_event_to_stream(
            Status(level="info", message=f"Splitting resume book: {filename}")
        )

        # Build categories for split
        categories = [
            {"name": cat.name, "description": cat.description}
            for cat in split_config.categories
        ]

        # Start split job
        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
            splitting_strategy=split_config.settings.splitting_strategy.model_dump(),
            project_id=project_id,
        )

        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.filename = filename
            state.file_hash = file_hash
            state.split_job_id = split_job.id

        return SplitJobStartedEvent()

    @step()
    async def complete_split(
        self,
        event: SplitJobStartedEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
    ) -> ResumeSegmentEvent | StopEvent:
        """Wait for split completion and emit extraction events for each resume."""
        state = await ctx.store.get_state()

        # Wait for split job
        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        if completed_job.result is None:
            ctx.write_event_to_stream(
                Status(level="error", message="Split job failed - no results")
            )
            raise ValueError("Split job failed - no results")

        segments = completed_job.result.segments

        # Filter to only resume segments
        resume_segments = [s for s in segments if s.category == "resume"]

        if not resume_segments:
            ctx.write_event_to_stream(
                Status(level="warning", message="No resumes found in the document")
            )
            return StopEvent(result=[])

        ctx.write_event_to_stream(
            Status(level="info", message=f"Found {len(resume_segments)} resumes to extract")
        )

        async with ctx.store.edit_state() as state:
            state.total_resumes = len(resume_segments)

        # Emit extraction events for each resume segment
        for idx, segment in enumerate(resume_segments):
            ctx.send_event(ResumeSegmentEvent(pages=segment.pages, segment_index=idx))

    @step(num_workers=4)
    async def extract_resume(
        self,
        event: ResumeSegmentEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Extraction Settings",
                description="Schema and settings for extracting resume data",
            ),
        ],
    ) -> ExtractedResumeEvent | ExtractedInvalidEvent:
        """Extract structured data from a single resume segment."""
        state = await ctx.store.get_state()
        pages = event.pages

        # Convert pages to page range string (1-indexed, as split output is 1-indexed)
        page_range = ",".join(str(p) for p in pages)

        logger.info(f"Extracting resume from pages {page_range}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Extracting resume {event.segment_index + 1} (pages {page_range})")
        )

        # Run extraction with page range
        config_dict = extract_config.settings.model_dump()
        config_dict["page_range"] = page_range

        extract_job = await llama_cloud_client.extraction.run(
            config=config_dict,
            data_schema=extract_config.json_schema,
            file_id=state.file_id,
            project_id=project_id,
        )

        await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

        extracted_result = await llama_cloud_client.extraction.jobs.get_result(extract_job.id)
        extract_run = await llama_cloud_client.extraction.runs.get(run_id=extracted_result.run_id)

        # Validate and parse extraction result
        schema_class = get_extraction_schema(extract_config.json_schema)
        try:
            data = ExtractedData.from_extraction_result(
                result=extract_run,
                schema=schema_class,
                file_name=f"{state.filename} - Resume {event.segment_index + 1}",
                file_id=state.file_id,
                file_hash=f"{state.file_hash}-{event.segment_index}" if state.file_hash else None,
            )
            return ExtractedResumeEvent(data=data, segment_index=event.segment_index)
        except InvalidExtractionData as e:
            logger.error(f"Invalid extraction data for resume {event.segment_index + 1}: {e}")
            return ExtractedInvalidEvent(data=e.invalid_item, segment_index=event.segment_index)

    @step()
    async def save_extracted_resume(
        self,
        event: ExtractedResumeEvent | ExtractedInvalidEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[AsyncLlamaCloud, Resource(get_llama_cloud_client)],
    ) -> StopEvent | None:
        """Save each extracted resume to Agent Data and check if all are done."""
        state = await ctx.store.get_state()
        extracted_data = event.data

        # Stream the extracted event to client
        if isinstance(event, ExtractedResumeEvent):
            ctx.write_event_to_stream(event)
        else:
            ctx.write_event_to_stream(event)

        # Remove past data for this specific resume if reprocessing
        if extracted_data.file_hash is not None:
            delete_result = await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
                filter={"file_hash": {"eq": extracted_data.file_hash}},
            )
            if delete_result.deleted_count > 0:
                logger.info(f"Removed {delete_result.deleted_count} existing record(s)")

        # Save the extracted data
        data_dict = extracted_data.model_dump()
        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=data_dict,
            deployment_name=agent_name or "_public",
            collection=EXTRACTED_DATA_COLLECTION,
        )

        candidate_name = getattr(extracted_data.data, "full_name", None) or f"Resume {event.segment_index + 1}"
        logger.info(f"Saved extracted data for {candidate_name}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Saved: {candidate_name}")
        )

        # Track progress
        async with ctx.store.edit_state() as state:
            state.extracted_count += 1
            state.saved_ids.append(item.id)
            current_count = state.extracted_count
            total = state.total_resumes
            saved_ids = state.saved_ids.copy()

        # Check if all resumes are extracted
        if current_count >= total:
            ctx.write_event_to_stream(
                Status(level="info", message=f"Completed! Extracted {total} resumes")
            )
            return StopEvent(result=saved_ids)

        return None


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.create(
            file=Path("resume_book.pdf").open("rb"),
            purpose="extract",
        )
        result = await workflow.run(start_event=FileEvent(file_id=file.id))
        print(f"Extracted {len(result)} resumes: {result}")

    asyncio.run(main())
