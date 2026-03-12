"""Checklist extraction pipeline — 4-step architecture.

This module orchestrates the end-to-end checklist extraction process:

Steps:
    1. PDF → Markdown  (MarkItDown + Azure Document Intelligence)
    2. Agentic exploration  (tool-calling loop discovers boundaries,
       split pattern, schema, and optional sections)
    3. Batch extraction  (deterministic LLM calls extract structured
       data using the agent's discovered items + schema)
    4. Hierarchical transformation  (restructure flat data into
       section-based hierarchy with metadata)

The pipeline is designed to handle PDF checklists of any structure
by using an adaptive agent in step 2 instead of hardcoded heuristics.

Example usage:
    >>> pipeline = ChecklistPipeline()
    >>> markdown = pipeline.step1_convert_pdf("checklist.pdf")
    >>> executor = pipeline.step2_agent_explore(markdown, images=[...])
    >>> flat_result = pipeline.step3_extract_all(executor.items, executor.schema_fields)
    >>> hierarchical = pipeline.step4_transform_to_hierarchy(
    ...     flat_result, sections=executor.sections
    ... )
    >>> print(hierarchical["checklistMeta"]["totalItems"])
    47
"""

import logging
from typing import List, Dict, Any, Optional, Callable

from llm_client import LLMClient, LLMClientError
from pdf_converter import convert_pdf_to_markdown
from agent import run_checklist_agent, ChecklistToolExecutor, AgentError

logger = logging.getLogger(__name__)

# Configuration constants
DEFAULT_BATCH_SIZE = 5
MAX_BATCH_SIZE = 20


class PipelineError(Exception):
    """Base exception for pipeline errors."""
    pass


class PDFConversionError(PipelineError):
    """Raised when PDF to markdown conversion fails."""
    pass


class ExtractionError(PipelineError):
    """Raised when structured data extraction fails."""
    pass


class ChecklistPipeline:
    """Extract structured checklist data from PDF documents.

    This pipeline uses a 4-step approach:
    1. Convert PDF to markdown using MarkItDown + Azure Document Intelligence
    2. Run an agentic loop to discover document structure (boundaries, items,
       schema, and optional sections)
    3. Extract structured data in batches using the discovered schema
    4. Transform flat data into hierarchical section-based structure

    Attributes:
        llm: LLMClient instance for API calls.
        BATCH_SIZE: Number of items per extraction batch (configurable).

    Example:
        >>> from image_extractor import extract_page_images
        >>> pipeline = ChecklistPipeline()
        >>> pipeline.BATCH_SIZE = 10  # Override default
        >>>
        >>> # Step 1: PDF to markdown
        >>> markdown = pipeline.step1_convert_pdf("checklist.pdf")
        >>>
        >>> # Step 2: Agent exploration
        >>> images = extract_page_images("checklist.pdf", num_pages=3)
        >>> executor = pipeline.step2_agent_explore(markdown, images=images)
        >>>
        >>> # Step 3: Batch extraction
        >>> flat_result = pipeline.step3_extract_all(executor.items, executor.schema_fields)
        >>>
        >>> # Step 4: Hierarchical transformation
        >>> result = pipeline.step4_transform_to_hierarchy(
        ...     flat_result, sections=executor.sections,
        ...     checklist_name="Safety Checklist"
        ... )
        >>> print(f"Extracted {result['checklistMeta']['totalItems']} items "
        ...       f"in {result['checklistMeta']['totalSections']} sections")
    """

    BATCH_SIZE = DEFAULT_BATCH_SIZE

    def __init__(self, batch_size: int = DEFAULT_BATCH_SIZE):
        """Initialize the pipeline.

        Args:
            batch_size: Number of checklist items per extraction batch (1-20).

        Raises:
            ValueError: If batch_size is out of range.
            LLMConfigurationError: If LLM client initialization fails.
        """
        if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
            raise ValueError(
                f"batch_size must be between 1 and {MAX_BATCH_SIZE}, got: {batch_size}"
            )

        self.llm = LLMClient()
        self.BATCH_SIZE = batch_size

        logger.info(
            "ChecklistPipeline initialized: batch_size=%d, model=%s",
            batch_size,
            self.llm.model,
        )

    # ------------------------------------------------------------------
    # Step 1 — PDF to Markdown
    # ------------------------------------------------------------------

    def step1_convert_pdf(self, pdf_path: str) -> str:
        """Convert a PDF file to markdown text.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Markdown text of the document.

        Raises:
            PDFConversionError: If PDF conversion fails.
            FileNotFoundError: If the PDF file doesn't exist.
        """
        try:
            logger.info("Converting PDF to markdown: %s", pdf_path)
            markdown = convert_pdf_to_markdown(pdf_path)

            if not markdown or not markdown.strip():
                raise PDFConversionError(f"PDF conversion produced empty output: {pdf_path}")

            logger.info(
                "PDF conversion complete: %d chars, ~%d lines",
                len(markdown),
                markdown.count("\n") + 1,
            )
            return markdown

        except Exception as e:
            logger.error("PDF conversion failed for %s: %s", pdf_path, e)
            if isinstance(e, PDFConversionError):
                raise
            raise PDFConversionError(f"Failed to convert PDF {pdf_path}: {e}") from e

    # ------------------------------------------------------------------
    # Step 2 — Agentic exploration (replaces old steps 2-4)
    # ------------------------------------------------------------------

    def step2_agent_explore(
        self,
        markdown: str,
        images: Optional[List[str]] = None,
        on_tool_call: Optional[Callable[[str, Dict, str], None]] = None,
    ) -> ChecklistToolExecutor:
        """Run the agentic loop to discover boundaries, items, and schema.

        The agent uses tools to explore the document iteratively:
        - preview_lines: Scan different regions
        - set_checklist_boundaries: Mark start/end
        - try_split_pattern: Test regex patterns
        - inspect_items: Verify split quality
        - set_schema: Define field structure

        Args:
            markdown: Full document markdown text.
            images: Optional base64 page images for visual context.
            on_tool_call: Optional callback(name, args, result_str) invoked
                after each tool execution. Useful for UI progress display.

        Returns:
            ChecklistToolExecutor with populated state:
                .checklist_md: Extracted checklist section
                .items: List of individual checklist items
                .schema_fields: Field definitions for extraction

        Raises:
            AgentError: If the agent fails to complete all required steps.
            ValueError: If markdown is empty.
        """
        if not markdown or not markdown.strip():
            raise ValueError("markdown cannot be empty")

        try:
            logger.info(
                "Starting agent exploration: %d chars, %d images",
                len(markdown),
                len(images) if images else 0,
            )

            executor = run_checklist_agent(
                self.llm,
                markdown,
                images=images,
                on_tool_call=on_tool_call,
            )

            logger.info(
                "Agent exploration complete: %d items, %d fields",
                len(executor.items),
                len(executor.schema_fields),
            )

            return executor

        except AgentError:
            # Already has good error message, just re-raise
            raise
        except Exception as e:
            logger.error("Agent exploration failed: %s", e)
            raise PipelineError(f"Agent exploration failed: {e}") from e

    # ------------------------------------------------------------------
    # Step 3 — Batch extraction
    # ------------------------------------------------------------------

    def step3_extract_all(
        self,
        items: List[str],
        schema_fields: List[Dict[str, str]],
    ) -> Dict[str, Any]:
        """Extract structured data from all items using the discovered schema.

        Processes items in batches to avoid token limits and enable progress
        tracking. Each batch is sent to the LLM for structured extraction.

        Args:
            items: List of individual checklist item texts.
            schema_fields: List of field dicts with 'name', 'description',
                'field_type' keys (from agent's set_schema call).

        Returns:
            Dict with 'schema', 'items', and 'total_items' keys:
                {
                    "schema": {"fields": [...]},
                    "items": [{field: value, ...}, ...],
                    "total_items": 47
                }

        Raises:
            ValueError: If items or schema_fields are empty/invalid.
            ExtractionError: If LLM extraction fails.
        """
        if not items:
            raise ValueError("items cannot be empty")

        if not schema_fields:
            raise ValueError("schema_fields cannot be empty")

        logger.info(
            "Starting batch extraction: %d items, %d fields, batch_size=%d",
            len(items),
            len(schema_fields),
            self.BATCH_SIZE,
        )

        # Build schema description for LLM prompt
        fields_desc = "\n".join(
            f"- {f['name']} ({f['field_type']}): {f['description']}"
            for f in schema_fields
        )

        all_extracted: List[Dict[str, Any]] = []
        num_batches = (len(items) + self.BATCH_SIZE - 1) // self.BATCH_SIZE

        for batch_num in range(num_batches):
            i = batch_num * self.BATCH_SIZE
            batch = items[i : i + self.BATCH_SIZE]

            try:
                logger.debug(
                    "Extracting batch %d/%d (%d items)",
                    batch_num + 1,
                    num_batches,
                    len(batch),
                )

                batch_items = self._extract_batch(batch, fields_desc, i)

                if not batch_items:
                    logger.warning(
                        "Batch %d/%d returned no items (LLM may have failed)",
                        batch_num + 1,
                        num_batches,
                    )
                elif len(batch_items) != len(batch):
                    logger.warning(
                        "Batch %d/%d: Expected %d items, got %d",
                        batch_num + 1,
                        num_batches,
                        len(batch),
                        len(batch_items),
                    )

                all_extracted.extend(batch_items)

            except LLMClientError as e:
                logger.error("Batch %d/%d extraction failed: %s", batch_num + 1, num_batches, e)
                raise ExtractionError(
                    f"LLM extraction failed for batch {batch_num + 1}/{num_batches}: {e}"
                ) from e
            except Exception as e:
                logger.error("Unexpected error in batch %d/%d: %s", batch_num + 1, num_batches, e)
                raise ExtractionError(
                    f"Extraction failed for batch {batch_num + 1}/{num_batches}: {e}"
                ) from e

        logger.info(
            "Batch extraction complete: %d items extracted from %d items",
            len(all_extracted),
            len(items),
        )

        if len(all_extracted) < len(items):
            logger.warning(
                "Extraction incomplete: got %d items, expected %d",
                len(all_extracted),
                len(items),
            )

        return {
            "schema": {"fields": schema_fields},
            "items": all_extracted,
            "total_items": len(all_extracted),
        }

    def _extract_batch(
        self,
        items: List[str],
        fields_desc: str,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Extract structured data from a batch of checklist items."""
        batch_text = "\n\n--- ITEM SEPARATOR ---\n\n".join(
            f"[Item {offset + i + 1}]\n{item}" for i, item in enumerate(items)
        )

        system_prompt = (
            "You are a data extraction expert. Extract structured data from "
            "the checklist items below.\n\n"
            f"Schema fields:\n{fields_desc}\n\n"
            "Rules:\n"
            f'- Return a JSON object with key "items" containing an array of objects\n'
            "- Each object must have exactly the fields listed above\n"
            f"- Extract data for ALL {len(items)} items provided\n"
            "- Use null for fields that are missing or not applicable\n"
            "- Preserve original text as closely as possible\n"
            "- For boolean fields, interpret yes/no/NA/pass/fail appropriately\n"
            "- For list fields, return an array of strings\n"
        )
        user_prompt = (
            f"Extract data from these {len(items)} checklist items:\n\n{batch_text}"
        )

        result = self.llm.json_call(system_prompt, user_prompt)
        return result.get("items", [])

    # ------------------------------------------------------------------
    # Step 4 — Hierarchical transformation
    # ------------------------------------------------------------------

    def step4_transform_to_hierarchy(
        self,
        flat_result: Dict[str, Any],
        sections: Optional[List[Dict[str, Any]]] = None,
        checklist_name: Optional[str] = None,
        checklist_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Transform flat extraction result into hierarchical section-based structure.

        Takes the flat JSON output from step 3 and restructures it into a
        hierarchical format with metadata and sectioned items, suitable for
        form generation and checklist management systems.

        Args:
            flat_result: Result dict from step3_extract_all with 'schema', 'items',
                'total_items' keys.
            sections: Optional section definitions from agent's identify_sections
                call. Each section has: sectionId, title, startItemIndex, endItemIndex.
                If not provided, a single default section is created.
            checklist_name: Optional human-readable checklist name for metadata.
            checklist_type: Optional checklist type/category for metadata.

        Returns:
            Dict with hierarchical structure:
                {
                    "checklistMeta": {
                        "checklistId": "...",
                        "name": "...",
                        "description": "...",
                        "version": "1.0",
                        "type": "...",
                        "totalSections": N,
                        "totalItems": M
                    },
                    "sections": [
                        {
                            "sectionId": "1",
                            "title": "...",
                            "order": 1,
                            "items": [
                                {
                                    "itemId": "1.1",
                                    "label": "...",
                                    "fieldType": "text",
                                    "required": true,
                                    "value": null,
                                    "order": 1,
                                    ... other extracted fields
                                }
                            ]
                        }
                    ]
                }

        Raises:
            ValueError: If flat_result is invalid or missing required keys.
        """
        if not flat_result:
            raise ValueError("flat_result cannot be empty")

        if "items" not in flat_result or "schema" not in flat_result:
            raise ValueError("flat_result must have 'items' and 'schema' keys")

        items = flat_result["items"]
        schema_fields = flat_result["schema"]["fields"]
        total_items = len(items)

        logger.info(
            "Transforming to hierarchical structure: %d items, %d sections",
            total_items,
            len(sections) if sections else 1,
        )

        # If no sections provided, create a single default section
        if not sections:
            sections = [
                {
                    "sectionId": "1",
                    "title": "Checklist Items",
                    "startItemIndex": 0,
                    "endItemIndex": total_items - 1,
                }
            ]
            logger.debug("No sections provided, created default section covering all items")

        # Build checklist metadata
        checklist_id = (checklist_name or "checklist").lower().replace(" ", "-")
        meta = {
            "checklistId": checklist_id,
            "name": checklist_name or "Extracted Checklist",
            "description": f"Checklist extracted from PDF with {total_items} items",
            "version": "1.0",
            "type": checklist_type or "General Checklist",
            "totalSections": len(sections),
            "totalItems": total_items,
        }

        # Build sections array
        hierarchical_sections = []

        for section_order, section in enumerate(sections, start=1):
            section_id = section["sectionId"]
            title = section["title"]
            start_idx = section["startItemIndex"]
            end_idx = section["endItemIndex"]

            # Extract items for this section
            section_items = []
            for item_order, global_idx in enumerate(range(start_idx, end_idx + 1), start=1):
                if global_idx >= len(items):
                    logger.warning(
                        "Section %s references item %d but only %d items available",
                        section_id,
                        global_idx,
                        len(items),
                    )
                    break

                extracted_item = items[global_idx]

                # Generate itemId (e.g., "1.1", "1.2", etc.)
                item_id = f"{section_id}.{item_order}"

                # Build rich item structure
                rich_item = {
                    "itemId": item_id,
                    "order": item_order,
                }

                # Merge extracted data
                rich_item.update(extracted_item)

                # Add default 'value' key if not present (for form initialization)
                # Set appropriate default based on fieldType
                if "value" not in rich_item:
                    field_type = rich_item.get("fieldType", "text")
                    if field_type in ["multiselect", "checkboxGroup", "file"]:
                        rich_item["value"] = []  # Array types
                    elif field_type == "checkbox":
                        rich_item["value"] = False  # Boolean
                    else:
                        rich_item["value"] = None  # Scalar types (text, number, date, select, radio, etc.)

                section_items.append(rich_item)

            hierarchical_sections.append(
                {
                    "sectionId": section_id,
                    "title": title,
                    "order": section_order,
                    "items": section_items,
                }
            )

        logger.info(
            "Hierarchical transformation complete: %d sections, %d total items",
            len(hierarchical_sections),
            sum(len(s["items"]) for s in hierarchical_sections),
        )

        return {
            "checklistMeta": meta,
            "sections": hierarchical_sections,
        }
