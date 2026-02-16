import asyncio
import json
import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from llama_cloud.types.extraction.extract_config_param import ExtractConfigParam
from llama_cloud.types.file_query_params import Filter
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import (
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    SplitConfig,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str
    file_hash: str | None = None


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    pass


class SplitCompletedEvent(Event):
    pass


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class ResumeSegment(BaseModel):
    """A segment representing an individual resume within the book."""

    category: str
    pages: list[int]
    confidence: str


class WorkflowState(BaseModel):
    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[ResumeSegment] = []
    extracted_ids: list[str] = []


class ProcessFileWorkflow(Workflow):
    """Split a resume book into individual resumes and extract structured data from each."""

    @step()
    async def start_split(
        self,
        event: FileEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        split_config: Annotated[
            SplitConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="split",
                label="Split Settings",
                description="Categories and settings for splitting the resume book",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Start splitting the resume book into individual resumes."""
        file_id = event.file_id
        logger.info(f"Processing resume book {file_id}")

        # Get file metadata
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        filename = file_metadata.name

        ctx.write_event_to_stream(
            Status(level="info", message=f"Splitting resume book: {filename}")
        )

        # Start split job
        categories = [
            {"name": cat.name, "description": cat.description}
            for cat in split_config.categories
        ]
        split_job = await llama_cloud_client.beta.split.create(
            categories=categories,
            document_input={"type": "file_id", "value": file_id},
            splitting_strategy=split_config.settings.splitting_strategy.model_dump(),
            project_id=project_id,
        )

        file_hash = event.file_hash or file_metadata.external_file_id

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
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
    ) -> SplitCompletedEvent:
        """Wait for split job to complete and store segment information."""
        state = await ctx.store.get_state()
        if state.split_job_id is None:
            raise ValueError("Split job ID cannot be null")

        completed_job = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        if completed_job.result is None:
            raise ValueError("Split job completed but has no result")

        segments = [
            ResumeSegment(
                category=seg.category,
                pages=seg.pages,
                confidence=seg.confidence_category,
            )
            for seg in completed_job.result.segments
        ]

        resume_count = len(segments)
        ctx.write_event_to_stream(
            Status(level="info", message=f"Found {resume_count} individual resumes")
        )

        async with ctx.store.edit_state() as state:
            state.segments = segments

        return SplitCompletedEvent()

    @step()
    async def extract_all_resumes(
        self,
        event: SplitCompletedEvent,
        ctx: Context[WorkflowState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Resume Extraction Settings",
                description="Schema and settings for extracting resume information",
            ),
        ],
    ) -> StopEvent:
        """Extract structured data from each resume segment and save for review."""
        state = await ctx.store.get_state()

        for i, segment in enumerate(state.segments, 1):
            ctx.write_event_to_stream(
                Status(level="info", message=f"Extracting resume {i} of {len(state.segments)}")
            )

            # Convert 1-indexed pages to comma-separated string for extraction
            page_range = ",".join(str(p) for p in segment.pages)

            # Run extraction on this segment
            extract_job = await llama_cloud_client.extraction.run(
                config=ExtractConfigParam(
                    **extract_config.settings.model_dump(),
                    page_range=page_range,
                ),
                data_schema=extract_config.json_schema,
                file_id=state.file_id,
                project_id=project_id,
            )

            await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

            extracted_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extracted_result.run_id
            )

            # Validate and create ExtractedData
            extracted_event: ExtractedEvent | ExtractedInvalidEvent
            try:
                logger.info(
                    f"Extracted data for resume {i}: {json.dumps(extracted_result.model_dump(), indent=2)}"
                )
                schema_class = get_extraction_schema(extract_config.json_schema)
                # Use segment-specific hash to allow deduplication per resume
                segment_hash = f"{state.file_hash}:pages:{page_range}" if state.file_hash else None
                data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=f"{state.filename} (pages {page_range})",
                    file_id=state.file_id,
                    file_hash=segment_hash,
                )
                extracted_event = ExtractedEvent(data=data)
            except InvalidExtractionData as e:
                logger.error(f"Error validating extracted data for resume {i}: {e}", exc_info=True)
                extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

            # Stream the extracted event to client
            ctx.write_event_to_stream(extracted_event)

            # Save extracted data for review
            extracted_data = extracted_event.data
            data_dict = extracted_data.model_dump()

            # Remove past data when reprocessing the same segment
            if extracted_data.file_hash is not None:
                delete_result = await llama_cloud_client.beta.agent_data.delete_by_query(
                    deployment_name=agent_name or "_public",
                    collection=EXTRACTED_DATA_COLLECTION,
                    filter={
                        "file_hash": {
                            "eq": extracted_data.file_hash,
                        },
                    },
                )
                if delete_result.deleted_count > 0:
                    logger.info(
                        f"Removed {delete_result.deleted_count} existing record(s) for resume {i}"
                    )

            # Save the new data
            item = await llama_cloud_client.beta.agent_data.agent_data(
                data=data_dict,
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
            )
            logger.info(f"Saved extracted data for resume {i}")

            async with ctx.store.edit_state() as s:
                s.extracted_ids.append(item.id)

        final_state = await ctx.store.get_state()
        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Completed extraction of {len(final_state.extracted_ids)} resumes",
            )
        )
        return StopEvent(result=final_state.extracted_ids)


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.create(
            file=Path("test.pdf").open("rb"),
            purpose="split",
        )
        await workflow.run(start_event=FileEvent(file_id=file.id))

    asyncio.run(main())
