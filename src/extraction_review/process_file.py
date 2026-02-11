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
from .config import (
    EXTRACTED_DATA_COLLECTION,
    ExtractConfig,
    SplitConfig,
    get_extraction_schema,
)

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    """Input event containing the resume book file to process."""

    file_id: str
    file_hash: str | None = None


class Status(Event):
    """Progress update for the client."""

    level: Literal["info", "warning", "error"]
    message: str


class SplitJobStartedEvent(Event):
    """Split job has been started."""

    pass


class SegmentReadyEvent(Event):
    """A resume segment is ready for extraction."""

    segment_index: int
    pages: list[int]


class ExtractedEvent(Event):
    """Extraction completed successfully."""

    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Extraction result failed validation."""

    data: ExtractedData[dict[str, Any]]


class ResumeSegment(BaseModel):
    """A segment representing one resume in the book."""

    pages: list[int]
    extract_job_id: str | None = None


class WorkflowState(BaseModel):
    """State for the resume book processing workflow."""

    file_id: str | None = None
    filename: str | None = None
    file_hash: str | None = None
    split_job_id: str | None = None
    segments: list[ResumeSegment] = []
    extracted_count: int = 0


class ProcessFileWorkflow(Workflow):
    """Split a resume book into individual resumes and extract candidate information from each."""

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
                description="Configuration for splitting the resume book into individual resumes",
            ),
        ],
    ) -> SplitJobStartedEvent:
        """Start splitting the resume book into individual resumes."""
        file_id = event.file_id
        logger.info(f"Processing resume book file {file_id}")

        # Get file metadata
        files = await llama_cloud_client.files.query(
            filter=Filter(file_ids=[file_id])
        )
        file_metadata = files.items[0]
        filename = file_metadata.name
        file_hash = event.file_hash or file_metadata.external_file_id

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

        async with ctx.store.edit_state() as state:
            state.file_id = file_id
            state.filename = filename
            state.file_hash = file_hash
            state.split_job_id = split_job.id

        return SplitJobStartedEvent()

    @step()
    async def complete_split_and_extract(
        self,
        event: SplitJobStartedEvent,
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
                description="Configuration for extracting candidate information from resumes",
            ),
        ],
    ) -> StopEvent:
        """Wait for split to complete, then extract data from each resume."""
        state = await ctx.store.get_state()

        # Wait for split job
        completed_split = await llama_cloud_client.beta.split.wait_for_completion(
            state.split_job_id,
            polling_interval=1.0,
        )

        if completed_split.result is None:
            ctx.write_event_to_stream(
                Status(level="error", message="Split job failed to produce results")
            )
            raise ValueError("Split job did not return results")

        segments = completed_split.result.segments
        resume_count = len(segments)

        ctx.write_event_to_stream(
            Status(level="info", message=f"Found {resume_count} resumes in the book")
        )

        # Process each resume segment
        extracted_ids: list[str] = []
        schema_class = get_extraction_schema(extract_config.json_schema)

        for idx, segment in enumerate(segments):
            resume_num = idx + 1
            pages = segment.pages
            page_range = ",".join(str(p) for p in pages)

            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Extracting resume {resume_num} of {resume_count} (pages {page_range})",
                )
            )

            # Run extraction for this segment
            extract_job = await llama_cloud_client.extraction.run(
                config={
                    **extract_config.settings.model_dump(),
                    "page_range": page_range,
                },
                data_schema=extract_config.json_schema,
                file_id=state.file_id,
                project_id=project_id,
            )

            await llama_cloud_client.extraction.jobs.wait_for_completion(
                extract_job.id
            )

            extracted_result = await llama_cloud_client.extraction.jobs.get_result(
                extract_job.id
            )
            extract_run = await llama_cloud_client.extraction.runs.get(
                run_id=extracted_result.run_id
            )

            # Validate and save extracted data
            extracted_event: ExtractedEvent | ExtractedInvalidEvent
            try:
                data = ExtractedData.from_extraction_result(
                    result=extract_run,
                    schema=schema_class,
                    file_name=f"{state.filename} - Resume {resume_num}",
                    file_id=state.file_id,
                    file_hash=f"{state.file_hash}:{resume_num}" if state.file_hash else None,
                )
                extracted_event = ExtractedEvent(data=data)
            except InvalidExtractionData as e:
                logger.error(f"Validation error for resume {resume_num}: {e}")
                extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

            ctx.write_event_to_stream(extracted_event)

            # Save to Agent Data
            extracted_data = extracted_event.data
            data_dict = extracted_data.model_dump()

            # Remove previous data for this specific resume if reprocessing
            if extracted_data.file_hash is not None:
                await llama_cloud_client.beta.agent_data.delete_by_query(
                    deployment_name=agent_name or "_public",
                    collection=EXTRACTED_DATA_COLLECTION,
                    filter={"file_hash": {"eq": extracted_data.file_hash}},
                )

            item = await llama_cloud_client.beta.agent_data.agent_data(
                data=data_dict,
                deployment_name=agent_name or "_public",
                collection=EXTRACTED_DATA_COLLECTION,
            )
            extracted_ids.append(item.id)

            # Get candidate name for status message
            data_as_dict = data_dict.get("data", {})
            candidate_name = data_as_dict.get("candidate_name") or "Unknown"
            ctx.write_event_to_stream(
                Status(
                    level="info",
                    message=f"Saved resume for {candidate_name}",
                )
            )

        ctx.write_event_to_stream(
            Status(
                level="info",
                message=f"Completed processing {resume_count} resumes",
            )
        )

        return StopEvent(result=extracted_ids)


workflow = ProcessFileWorkflow(timeout=None)
