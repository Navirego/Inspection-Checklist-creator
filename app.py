"""Streamlit web application for checklist extraction from PDF documents.

This app provides a user-friendly interface for the 4-step checklist
extraction pipeline:
  1. PDF → Markdown conversion
  2. Agentic document structure discovery
  3. Batch structured data extraction
  4. Hierarchical transformation into section-based structure

Features:
- File upload with drag-and-drop
- Configurable batch size and image context
- Real-time progress display with agent tool calls
- Multiple result views (JSON, Sections, Agent Log, Markdown, Items)
- Hierarchical output with metadata and sectioned items
- Error handling with full traceback display
"""

import streamlit as st
import json
import tempfile
import os
import traceback
import logging
from typing import Dict, Any

from pipeline import ChecklistPipeline, PipelineError
from image_extractor import extract_page_images, ImageExtractionError

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# UI Configuration
DEFAULT_BATCH_SIZE = 5
MIN_BATCH_SIZE = 1
MAX_BATCH_SIZE = 20
DEFAULT_NUM_SAMPLE_PAGES = 3
MIN_NUM_SAMPLE_PAGES = 0
MAX_NUM_SAMPLE_PAGES = 10

st.set_page_config(page_title="Checklist Creator", layout="wide")
st.title("Checklist Creator")
st.markdown("Upload a PDF containing a checklist to extract structured JSON data.")


# ──────────────────────────────────────────────────────────────────────
# Helper functions
# ──────────────────────────────────────────────────────────────────────

def _summarize_args(name: str, args: Dict[str, Any]) -> str:
    """Create a short human-readable summary of tool arguments.

    Args:
        name: Tool name.
        args: Tool arguments dictionary.

    Returns:
        Concise string summarizing the arguments.
    """
    if name == "preview_lines":
        return f"lines {args.get('start_line')}-{args.get('end_line')}"
    if name == "set_checklist_boundaries":
        return f"lines {args.get('start_line')}-{args.get('end_line')}"
    if name == "try_split_pattern":
        pattern = args.get("pattern", "")
        if len(pattern) > 40:
            pattern = pattern[:37] + "..."
        return f'"{pattern}"'
    if name == "inspect_items":
        indices = args.get("item_indices", [])
        return f"items {indices}"
    if name == "set_schema":
        fields = args.get("fields", [])
        names = [f.get("name", "?") for f in fields]
        return f"{len(names)} fields: {', '.join(names)}"
    if name == "identify_sections":
        sections = args.get("sections", [])
        return f"{len(sections)} sections"
    return json.dumps(args)


def _summarize_result(name: str, result_json: Dict[str, Any]) -> str:
    """Create a short human-readable summary of tool results.

    Args:
        name: Tool name.
        result_json: Tool result dictionary (parsed from JSON string).

    Returns:
        Concise string summarizing the result status.
    """
    if not result_json.get("success"):
        error = result_json.get('error', 'unknown error')
        # Truncate long error messages
        if len(error) > 100:
            error = error[:97] + "..."
        return f"ERROR: {error}"

    if name == "preview_lines":
        return f"{result_json.get('line_count', '?')} lines"
    if name == "set_checklist_boundaries":
        return (
            f"{result_json.get('line_count', '?')} lines, "
            f"{result_json.get('total_characters', '?'):,} chars"
        )
    if name == "try_split_pattern":
        return f"{result_json.get('item_count', '?')} items"
    if name == "inspect_items":
        return f"{len(result_json.get('inspected', {}))} items shown"
    if name == "set_schema":
        rich_count = result_json.get('rich_metadata_count', 0)
        field_count = result_json.get('field_count', '?')
        if rich_count > 0:
            return f"{field_count} fields ({rich_count} with rich metadata)"
        return f"{field_count} fields"
    if name == "identify_sections":
        return f"{result_json.get('section_count', '?')} sections covering {result_json.get('total_items_covered', '?')} items"
    return "ok"


def _reset_session_state():
    """Reset all session state keys for a new processing run."""
    for key in [
        "result", "flat_result", "markdown", "checklist_md", "checklist_items",
        "schema_info", "sections_info", "agent_log", "error", "traceback",
    ]:
        st.session_state[key] = None


# ──────────────────────────────────────────────────────────────────────
# Session state initialization
# ──────────────────────────────────────────────────────────────────────

for key in [
    "result", "flat_result", "markdown", "checklist_md", "checklist_items",
    "schema_info", "sections_info", "agent_log", "error", "traceback",
]:
    if key not in st.session_state:
        st.session_state[key] = None


# ──────────────────────────────────────────────────────────────────────
# Sidebar settings
# ──────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")
    batch_size = st.number_input(
        "Extraction batch size",
        min_value=MIN_BATCH_SIZE,
        max_value=MAX_BATCH_SIZE,
        value=DEFAULT_BATCH_SIZE,
        help="Number of checklist items sent to the LLM per extraction call",
    )
    num_sample_pages = st.number_input(
        "Sample pages for visual context",
        min_value=MIN_NUM_SAMPLE_PAGES,
        max_value=MAX_NUM_SAMPLE_PAGES,
        value=DEFAULT_NUM_SAMPLE_PAGES,
        help=(
            "Number of PDF pages to extract as images and send to the LLM "
            "alongside text during agent exploration. Pages are selected "
            "from the center of the document. Set to 0 to disable (text-only mode)."
        ),
    )


# ──────────────────────────────────────────────────────────────────────
# File upload and processing
# ──────────────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader("Upload a PDF checklist", type=["pdf"])

if uploaded_file:
    if st.button("Process Checklist", type="primary"):
        # Reset previous results
        _reset_session_state()

        # Write upload to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path = tmp.name

        try:
            pipeline = ChecklistPipeline(batch_size=batch_size)

            with st.status("Processing checklist...", expanded=True) as status:
                # Step 1 — PDF to Markdown
                st.write("**Step 1/3:** Converting PDF to Markdown...")
                try:
                    st.session_state["markdown"] = pipeline.step1_convert_pdf(tmp_path)
                    st.write(
                        f"Converted — {len(st.session_state['markdown']):,} characters "
                        f"of markdown"
                    )
                except Exception as e:
                    logger.error("Step 1 failed: %s", e)
                    raise PipelineError(f"PDF conversion failed: {e}") from e

                # Extract page images (while temp file still exists)
                page_images = None
                if num_sample_pages > 0:
                    st.write(
                        f"Extracting {num_sample_pages} sample page images "
                        f"from center region..."
                    )
                    try:
                        page_images = extract_page_images(
                            tmp_path, num_pages=num_sample_pages
                        )
                        if page_images:
                            st.write(
                                f"Extracted **{len(page_images)}** page images "
                                f"for visual context"
                            )
                        else:
                            st.write("No page images extracted (PDF may be empty)")
                            page_images = None
                    except ImageExtractionError as e:
                        logger.warning("Image extraction failed: %s", e)
                        st.warning(f"Could not extract images: {e}. Continuing with text-only.")
                        page_images = None

                # Step 2 — Agentic exploration
                st.write("**Step 2/3:** Agent exploring document structure...")

                agent_log = []

                def on_tool_call(name, args, result_str):
                    result_data = json.loads(result_str)
                    args_summary = _summarize_args(name, args)
                    result_summary = _summarize_result(name, result_data)
                    log_entry = {
                        "tool": name,
                        "args": args,
                        "args_summary": args_summary,
                        "result_summary": result_summary,
                        "success": result_data.get("success", False),
                    }
                    agent_log.append(log_entry)
                    st.write(f"  → **{name}**({args_summary}) → {result_summary}")

                try:
                    executor = pipeline.step2_agent_explore(
                        st.session_state["markdown"],
                        images=page_images,
                        on_tool_call=on_tool_call,
                    )

                    st.session_state["checklist_md"] = executor.checklist_md
                    st.session_state["checklist_items"] = executor.items
                    st.session_state["schema_info"] = {
                        "fields": [f["name"] for f in executor.schema_fields],
                        "details": executor.schema_fields,
                    }
                    st.session_state["sections_info"] = executor.sections
                    st.session_state["agent_log"] = agent_log

                    sections_msg = ""
                    if executor.sections:
                        sections_msg = f", **{len(executor.sections)}** sections"

                    st.write(
                        f"Agent complete — **{len(executor.items)}** items, "
                        f"**{len(executor.schema_fields)}** schema fields"
                        f"{sections_msg}: "
                        f"`{', '.join(f['name'] for f in executor.schema_fields)}`"
                    )
                except Exception as e:
                    logger.error("Step 2 failed: %s", e)
                    raise PipelineError(f"Agent exploration failed: {e}") from e

                # Step 3 — Batch extraction
                n = len(executor.items)
                st.write(
                    f"**Step 3/4:** Extracting data from {n} items "
                    f"(batches of {batch_size})..."
                )
                try:
                    flat_result = pipeline.step3_extract_all(
                        executor.items, executor.schema_fields
                    )
                    st.session_state["flat_result"] = flat_result
                    st.write(
                        f"Extracted **{flat_result['total_items']}** items"
                    )
                except Exception as e:
                    logger.error("Step 3 failed: %s", e)
                    raise PipelineError(f"Data extraction failed: {e}") from e

                # Step 4 — Hierarchical transformation
                st.write("**Step 4/4:** Transforming to hierarchical structure...")
                try:
                    st.session_state["result"] = pipeline.step4_transform_to_hierarchy(
                        flat_result,
                        sections=executor.sections,
                        checklist_name=uploaded_file.name.replace(".pdf", ""),
                        checklist_type="Extracted Checklist",
                    )
                    meta = st.session_state["result"]["checklistMeta"]
                    st.write(
                        f"Transformed — **{meta['totalSections']}** sections, "
                        f"**{meta['totalItems']}** items"
                    )
                except Exception as e:
                    logger.error("Step 4 failed: %s", e)
                    raise PipelineError(f"Hierarchical transformation failed: {e}") from e

                status.update(label="Processing complete!", state="complete")

        except Exception as e:
            st.session_state["error"] = str(e)
            st.session_state["traceback"] = traceback.format_exc()
            logger.error("Pipeline failed: %s\n%s", e, st.session_state["traceback"])

        finally:
            # Clean up temp file
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except Exception as e:
                    logger.warning("Failed to delete temp file %s: %s", tmp_path, e)


# ──────────────────────────────────────────────────────────────────────
# Display results
# ──────────────────────────────────────────────────────────────────────

if st.session_state.get("error"):
    st.error(f"Pipeline error: {st.session_state['error']}")
    if st.session_state.get("traceback"):
        with st.expander("Full traceback", expanded=False):
            st.code(st.session_state["traceback"], language="python")

if st.session_state.get("result"):
    tab_json, tab_sections, tab_agent, tab_md, tab_checklist, tab_flat = st.tabs(
        ["JSON Result", "Sections View", "Agent Log", "Full Markdown", "Checklist Section", "Flat Items"]
    )

    with tab_json:
        st.download_button(
            "Download JSON",
            json.dumps(st.session_state["result"], indent=2, ensure_ascii=False),
            file_name="checklist.json",
            mime="application/json",
        )
        st.json(st.session_state["result"])

    with tab_sections:
        result = st.session_state["result"]
        meta = result["checklistMeta"]
        sections = result["sections"]

        # Display metadata
        st.subheader("Checklist Metadata")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Sections", meta["totalSections"])
        with col2:
            st.metric("Total Items", meta["totalItems"])
        with col3:
            st.metric("Version", meta["version"])

        st.write(f"**Name:** {meta['name']}")
        st.write(f"**Type:** {meta['type']}")
        st.write(f"**ID:** `{meta['checklistId']}`")

        st.divider()

        # Display sections
        st.subheader("Sections & Items")
        for section in sections:
            with st.expander(
                f"📋 Section {section['sectionId']}: {section['title']} "
                f"({len(section['items'])} items)",
                expanded=False
            ):
                for item in section["items"]:
                    st.markdown(f"**{item['itemId']}** (order: {item['order']})")
                    # Display all fields in the item
                    item_display = {k: v for k, v in item.items() if k not in ["itemId", "order"]}
                    st.json(item_display)
                    st.divider()

    with tab_agent:
        log = st.session_state.get("agent_log") or []
        st.write(f"**{len(log)} tool calls** during exploration")
        for i, entry in enumerate(log):
            icon = "✅" if entry.get("success") else "❌"
            st.markdown(
                f"{icon} **{i + 1}.** `{entry['tool']}`({entry['args_summary']}) "
                f"→ {entry['result_summary']}"
            )

    with tab_md:
        st.text_area(
            "Full document markdown",
            st.session_state.get("markdown", ""),
            height=500,
            disabled=True,
        )

    with tab_checklist:
        st.text_area(
            "Extracted checklist section",
            st.session_state.get("checklist_md", ""),
            height=500,
            disabled=True,
        )

    with tab_flat:
        flat = st.session_state.get("flat_result")
        if flat:
            st.write(f"**{flat['total_items']} items** (before hierarchical transformation)")
            st.json(flat)
        else:
            st.info("Flat result not available (may be using older session data)")
