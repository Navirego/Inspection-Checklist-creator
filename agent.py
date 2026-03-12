"""Agentic tool-calling loop for checklist document analysis.

The agent uses tools to explore a markdown document, identify the checklist
section, split it into items, discover the schema, and identify logical
sections — all through an iterative observe-and-adjust loop instead of
blind one-shot prediction.

Two-phase architecture:
  Phase 1 (this module): Tool-calling exploration loop
  Phase 2 (pipeline.py):  Deterministic batch extraction + transformation

The agent has 6 tools:
  - preview_lines: View a range of lines from the document
  - set_checklist_boundaries: Mark where the checklist starts/ends
  - try_split_pattern: Test a regex split pattern and see results
  - inspect_items: View full content of specific items
  - set_schema: Define the field schema for items
  - identify_sections: Group items into logical sections

The agent iterates until it completes all required steps or hits the
max iteration limit.
"""

import re
import json
import logging
from typing import List, Dict, Any, Optional, Callable

from llm_client import LLMClient, build_multimodal_content

logger = logging.getLogger(__name__)

# Configuration constants
MAX_ITERATIONS = 15
MAX_PREVIEW_LINES = 200  # Max lines per preview_lines call
MAX_INSPECT_ITEMS = 5    # Max items per inspect_items call
MAX_ITEM_PREVIEW_CHARS = 80  # Chars shown per item in try_split_pattern preview
MAX_ITEMS_SHOWN = 15     # Max items previewed in try_split_pattern
MIN_ITEMS_REQUIRED = 2    # Minimum items needed for valid split
MAX_FIELD_NAME_LENGTH = 100
MAX_FIELD_DESC_LENGTH = 500
MAX_SECTION_TITLE_LENGTH = 200
MAX_SECTIONS = 50  # Maximum number of sections allowed


class AgentError(Exception):
    """Base exception for agent errors."""
    pass


class AgentIncompleteError(AgentError):
    """Raised when agent finishes without completing all required steps."""
    pass


class ToolExecutionError(AgentError):
    """Raised when a tool execution fails unexpectedly."""
    pass

# ──────────────────────────────────────────────────────────────────────
# Tool definitions (OpenAI function-calling format)
# ──────────────────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "preview_lines",
            "description": (
                "View a range of lines from the markdown document. "
                "Each line is shown with its [L##] line number prefix. "
                "Use this to scan the document and understand its structure. "
                "Maximum 200 lines per call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_line": {
                        "type": "integer",
                        "description": "1-based starting line number",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "1-based ending line number (inclusive)",
                    },
                },
                "required": ["start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_checklist_boundaries",
            "description": (
                "Mark where the checklist section starts and ends. "
                "Lines outside these boundaries (headers, footers, signatures) "
                "will be excluded. Use preview_lines first to identify the "
                "correct boundaries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_line": {
                        "type": "integer",
                        "description": (
                            "1-based line number where the checklist BEGINS"
                        ),
                    },
                    "end_line": {
                        "type": "integer",
                        "description": (
                            "1-based line number where the checklist ENDS (inclusive). "
                            "Use total_lines if the checklist goes to the end."
                        ),
                    },
                },
                "required": ["start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "try_split_pattern",
            "description": (
                "Test a Python regex pattern to split the checklist into "
                "individual items. The pattern is used with re.split(pattern, text). "
                "Use lookahead (?=...) to preserve item content. "
                "Returns the number of items produced and a preview of each. "
                "You can call this multiple times to try different patterns — "
                "the last successful call's results are kept."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": (
                            "Python regex pattern for re.split(). "
                            "Use lookahead (?=...) so item content is preserved. "
                            "Common patterns: '(?=\\n\\d+\\.)' for numbered items, "
                            "'(?=\\n- \\[)' for checkboxes, '(?=\\n\\|)' for table rows."
                        ),
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_items",
            "description": (
                "View the full text content of specific items after splitting. "
                "Use this to verify the split quality before defining the schema. "
                "Maximum 5 items per call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "item_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": (
                            "0-based indices of items to inspect. "
                            "Max 5 items per call."
                        ),
                    },
                },
                "required": ["item_indices"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_schema",
            "description": (
                "Define the schema (list of fields) for checklist items. "
                "Call this after inspecting items to understand their structure. "
                "Each field needs a name, description, and type."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "fields": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "snake_case field name",
                                },
                                "description": {
                                    "type": "string",
                                    "description": "What this field represents",
                                },
                                "field_type": {
                                    "type": "string",
                                    "enum": ["string", "number", "boolean", "list"],
                                    "description": "Data type of the field",
                                },
                            },
                            "required": ["name", "description", "field_type"],
                        },
                        "description": "List of field definitions for the schema",
                    },
                },
                "required": ["fields"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_sections",
            "description": (
                "Identify logical section groupings in the checklist items. "
                "After splitting items, use this to group them into sections "
                "based on headings, categories, or logical divisions. "
                "Each section needs an ID, title, and the item index range it covers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "sections": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "sectionId": {
                                    "type": "string",
                                    "description": "Unique section identifier (e.g., '1', '2', 'section_a')",
                                },
                                "title": {
                                    "type": "string",
                                    "description": "Human-readable section title",
                                },
                                "startItemIndex": {
                                    "type": "integer",
                                    "description": "0-based index of first item in this section",
                                },
                                "endItemIndex": {
                                    "type": "integer",
                                    "description": "0-based index of last item in this section (inclusive)",
                                },
                            },
                            "required": ["sectionId", "title", "startItemIndex", "endItemIndex"],
                        },
                        "description": "List of section definitions covering all items",
                    },
                },
                "required": ["sections"],
            },
        },
    },
]


# ──────────────────────────────────────────────────────────────────────
# System prompt
# ──────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a document analysis agent. Your goal is to analyze a checklist \
document that has been converted to markdown, identify its structure, \
and prepare it for structured data extraction.

You have tools to explore the document, identify the checklist section, \
split it into individual items, define a schema for the items, and \
optionally group items into logical sections.

**Your workflow:**
1. Use `preview_lines` to scan different regions of the document and \
understand its overall structure (headers, checklist body, footers).
2. Use `set_checklist_boundaries` to mark where the actual checklist \
content starts and ends (excluding headers, signatures, footers, etc.).
3. Use `try_split_pattern` to find a regex that correctly splits the \
checklist into individual items. If a pattern produces too few or too \
many items, try a different one. You can call this multiple times.
4. Use `inspect_items` to verify the split quality — check that each \
item contains a complete, self-contained checklist entry.
5. Use `set_schema` to define the fields present in each checklist item \
(e.g., item_number, question, status, remarks).
6. OPTIONALLY use `identify_sections` to group items into logical sections \
if the checklist has clear section headings or categories.

**Important guidelines:**
- Start by previewing the beginning (lines 1-50), middle, and end of \
the document to understand its layout.
- When setting boundaries, be inclusive — it's better to include a few \
extra lines than to cut off checklist items.
- For split patterns, use Python `re` syntax with lookahead `(?=...)` \
so item content is preserved after splitting.
- If a split pattern produces only 1-2 items, the pattern is wrong — \
try a different delimiter or structure.
- Inspect at least 2-3 items (first, middle, last) to verify quality.
- Be thorough with schema discovery — capture every distinct piece of \
information (IDs, questions, statuses, remarks, references, etc.).
- You MUST call set_checklist_boundaries, try_split_pattern (with a \
pattern that produces multiple items), and set_schema before finishing.

**Schema field format:**
When calling `set_schema`, provide rich metadata for each field. Basic format:
  {"name": "field_name", "description": "...", "field_type": "string"}

You can also include OPTIONAL rich metadata keys:
  - "label": Human-readable display name (e.g., "Report Number")
  - "fieldType": UI input type (see examples below)
  - "required": Boolean indicating if field is mandatory
  - "placeholder": Hint text for text/textarea fields
  - "options": Array of {label, value} for select/radio/multiselect/checkboxGroup fields
  - "accept": Array of MIME types for file fields
  - "multiple": Boolean for multi-file fields

**Field type examples:**

Text input:
  {"name": "report_number", "description": "Unique report identifier", \
"field_type": "string", "label": "Report Number", "fieldType": "text", \
"required": true}

Long text (textarea):
  {"name": "remarks", "description": "Additional observations", \
"field_type": "string", "label": "Remarks", "fieldType": "textarea", \
"required": false}

Number:
  {"name": "temperature", "description": "Temperature reading in Celsius", \
"field_type": "number", "label": "Temperature (°C)", "fieldType": "number", \
"required": false}

Date:
  {"name": "survey_date", "description": "Date of survey", \
"field_type": "string", "label": "Survey Date", "fieldType": "date", \
"required": true}

Datetime:
  {"name": "survey_start", "description": "Start time of survey", \
"field_type": "string", "label": "Survey Start (Local Time)", \
"fieldType": "datetime", "required": true}

Select dropdown:
  {"name": "status", "description": "Inspection status", \
"field_type": "string", "label": "Status", "fieldType": "select", \
"required": true, "options": [{"label": "Pass", "value": "pass"}, \
{"label": "Fail", "value": "fail"}, {"label": "N/A", "value": "na"}]}

Radio buttons:
  {"name": "calibrated", "description": "Equipment calibrated?", \
"field_type": "string", "label": "Calibration Status", "fieldType": "radio", \
"required": false, "options": [{"label": "Yes", "value": "yes"}, \
{"label": "No", "value": "no"}]}

Checkbox:
  {"name": "confirmed", "description": "Confirmation checkbox", \
"field_type": "boolean", "label": "Confirmed", "fieldType": "checkbox", \
"required": false}

File upload:
  {"name": "photos", "description": "Supporting photos", \
"field_type": "list", "label": "Upload Photos", "fieldType": "file", \
"required": false, "accept": ["image/png", "image/jpeg"], "multiple": true}

Multiselect dropdown (multiple selections allowed):
  {"name": "certificates", "description": "Available certificates", \
"field_type": "list", "label": "Available Certificates", "fieldType": "multiselect", \
"required": false, "options": [{"label": "Class Certificate", "value": "class_cert"}, \
{"label": "P&I Certificate", "value": "pi_cert"}, {"label": "Load Line", "value": "load_line"}], \
"value": []}

Checkbox group (multiple checkboxes):
  {"name": "safety_equipment", "description": "Safety equipment available", \
"field_type": "list", "label": "Safety Equipment Available", "fieldType": "checkboxGroup", \
"required": false, "options": [{"label": "Life Jackets", "value": "life_jackets"}, \
{"label": "Fire Extinguishers", "value": "fire_extinguishers"}, \
{"label": "Emergency Flares", "value": "emergency_flares"}], "value": []}

Text with placeholder:
  {"name": "inspector_name", "description": "Full name of inspector", \
"field_type": "string", "label": "Inspector Name", "fieldType": "text", \
"required": true, "placeholder": "Enter full name", "value": ""}

**Note:** Not all fields will have rich metadata — basic fields with just \
name/description/field_type are perfectly valid. Only include rich metadata \
when you observe clear patterns in the checklist (dropdowns, dates, file \
references, etc.).\
"""


# ──────────────────────────────────────────────────────────────────────
# Tool executor (maintains state across the agentic loop)
# ──────────────────────────────────────────────────────────────────────

class ChecklistToolExecutor:
    """Execute agent tools and maintain mutable state.

    The agent calls tools in sequence — preview, set boundaries, try splits,
    inspect, set schema. This class holds the evolving state so the agent
    can observe and adjust.

    Attributes:
        lines: Document split into lines for line-number based access.
        total_lines: Total number of lines in the document.
        markdown: Full document markdown text.
        checklist_md: Extracted checklist section (set by set_checklist_boundaries).
        items: Individual checklist items (set by try_split_pattern).
        schema_fields: Field definitions (set by set_schema).

    Note:
        All tool methods return JSON-serializable dicts with a 'success' key.
        Errors are returned as {"success": False, "error": "..."}  rather than
        raising exceptions, so the agent can see and respond to failures.
    """

    def __init__(self, markdown: str):
        """Initialize the executor with the document text.

        Args:
            markdown: Full document markdown text.

        Raises:
            ValueError: If markdown is empty.
        """
        if not markdown or not markdown.strip():
            raise ValueError("markdown cannot be empty")

        self.lines = markdown.split("\n")
        self.total_lines = len(self.lines)
        self.markdown = markdown

        # Mutable state — set progressively by agent tool calls
        self.checklist_md: Optional[str] = None
        self.items: Optional[List[str]] = None
        self.schema_fields: Optional[List[Dict[str, str]]] = None
        self.sections: Optional[List[Dict[str, Any]]] = None

        logger.debug(
            "ChecklistToolExecutor initialized: %d lines, %d chars",
            self.total_lines,
            len(markdown),
        )

    def execute(self, tool_name: str, args: Dict[str, Any]) -> str:
        """Dispatch to the correct tool method and return JSON string result.

        Args:
            tool_name: Name of the tool to execute.
            args: Tool arguments as a dictionary.

        Returns:
            JSON string with tool result. Always includes a 'success' key.

        Note:
            Errors are caught and returned as JSON {"success": False, "error": "..."}
            rather than raising exceptions. This allows the agent to observe
            and respond to failures in its next iteration.
        """
        dispatch = {
            "preview_lines": self._preview_lines,
            "set_checklist_boundaries": self._set_checklist_boundaries,
            "try_split_pattern": self._try_split_pattern,
            "inspect_items": self._inspect_items,
            "set_schema": self._set_schema,
            "identify_sections": self._identify_sections,
        }

        handler = dispatch.get(tool_name)
        if not handler:
            error = f"Unknown tool '{tool_name}'. Available: {list(dispatch.keys())}"
            logger.error(error)
            return json.dumps({"success": False, "error": error})

        try:
            result = handler(**args)
            return json.dumps(result, ensure_ascii=False)
        except TypeError as e:
            # Invalid arguments for the tool
            error = f"Invalid arguments for {tool_name}: {e}"
            logger.error(error)
            return json.dumps({"success": False, "error": error})
        except Exception as e:
            logger.exception("Tool %s failed unexpectedly", tool_name)
            return json.dumps({"success": False, "error": f"Tool execution error: {e}"})

    # ── Tool implementations ──

    def _preview_lines(self, start_line: int, end_line: int) -> Dict[str, Any]:
        """Return lines with [L##] prefixes.

        Args:
            start_line: 1-based starting line number.
            end_line: 1-based ending line number (inclusive).

        Returns:
            Dict with success status, line count, and content.
        """
        # Clamp to valid range
        start = max(1, min(start_line, self.total_lines))
        end = max(start, min(end_line, self.total_lines))

        # Enforce max preview limit
        if end - start + 1 > MAX_PREVIEW_LINES:
            end = start + MAX_PREVIEW_LINES - 1
            logger.debug(
                "Preview clamped to %d lines (requested %d-%d)",
                MAX_PREVIEW_LINES,
                start_line,
                end_line,
            )

        preview = []
        for i in range(start - 1, end):  # convert to 0-based
            preview.append(f"[L{i + 1}] {self.lines[i]}")

        return {
            "success": True,
            "total_lines_in_document": self.total_lines,
            "showing_lines": f"{start}-{end}",
            "line_count": len(preview),
            "content": "\n".join(preview),
        }

    def _set_checklist_boundaries(
        self, start_line: int, end_line: int
    ) -> Dict[str, Any]:
        """Slice the document to just the checklist section."""
        start = max(1, min(start_line, self.total_lines))
        end = max(start, min(end_line, self.total_lines))

        selected = self.lines[start - 1 : end]  # 1-based → 0-based, inclusive
        self.checklist_md = "\n".join(selected)

        # Show confirmation: first/last few lines
        first_lines = selected[:3]
        last_lines = selected[-3:] if len(selected) > 3 else []

        return {
            "success": True,
            "lines_selected": f"{start}-{end}",
            "total_characters": len(self.checklist_md),
            "line_count": len(selected),
            "first_lines": first_lines,
            "last_lines": last_lines,
        }

    def _try_split_pattern(self, pattern: str) -> Dict[str, Any]:
        """Test a regex split pattern on the checklist section.

        Args:
            pattern: Python regex pattern for re.split().

        Returns:
            Dict with success status, item count, and preview of split items.

        Note:
            If successful, stores the items in self.items (latest split wins).
            The agent can try multiple patterns — the last successful one is kept.
        """
        if not self.checklist_md:
            return {
                "success": False,
                "error": "No checklist boundaries set. Call set_checklist_boundaries first.",
            }

        if not pattern or not pattern.strip():
            return {
                "success": False,
                "error": "Pattern cannot be empty",
            }

        # Validate and compile regex with safety checks
        try:
            # Basic safety: reject patterns that look dangerous
            if len(pattern) > 500:
                return {
                    "success": False,
                    "error": f"Pattern too long ({len(pattern)} chars). Max 500 chars.",
                    "pattern": pattern[:100] + "...",
                }

            compiled = re.compile(pattern, re.MULTILINE)

        except re.error as e:
            return {
                "success": False,
                "error": f"Invalid regex syntax: {e}",
                "pattern": pattern,
            }
        except Exception as e:
            logger.error("Unexpected error compiling regex: %s", e)
            return {
                "success": False,
                "error": f"Failed to compile pattern: {e}",
            }

        # Perform split
        try:
            raw_items = compiled.split(self.checklist_md)
        except Exception as e:
            logger.error("Regex split failed: %s", e)
            return {
                "success": False,
                "error": f"Split operation failed: {e}",
                "pattern": pattern,
            }

        items = [s.strip() for s in raw_items if s.strip()]

        if len(items) < MIN_ITEMS_REQUIRED:
            return {
                "success": False,
                "error": (
                    f"Pattern produced only {len(items)} item(s), need at least {MIN_ITEMS_REQUIRED}. "
                    "The pattern is too broad or doesn't match the document structure. "
                    "Try a different delimiter."
                ),
                "pattern": pattern,
                "item_count": len(items),
            }

        # Store the items (latest successful split wins)
        self.items = items
        logger.debug("Split produced %d items with pattern: %s", len(items), pattern[:50])

        # Build preview of each item
        previews = []
        for i, item in enumerate(items):
            if i >= MAX_ITEMS_SHOWN:
                previews.append(f"  ... and {len(items) - MAX_ITEMS_SHOWN} more items")
                break
            snippet = item[:MAX_ITEM_PREVIEW_CHARS].replace("\n", " ")
            if len(item) > MAX_ITEM_PREVIEW_CHARS:
                snippet += "..."
            previews.append(f"  [{i}] {snippet}")

        return {
            "success": True,
            "pattern": pattern,
            "item_count": len(items),
            "previews": "\n".join(previews),
        }

    def _inspect_items(self, item_indices: List[int]) -> Dict[str, Any]:
        """Return full text of specific items.

        Args:
            item_indices: List of 0-based item indices to inspect.

        Returns:
            Dict with success status and item content.
        """
        if not self.items:
            return {
                "success": False,
                "error": "No items available. Call try_split_pattern first.",
            }

        if not item_indices:
            return {
                "success": False,
                "error": "No indices provided",
            }

        # Limit number of items to inspect
        indices = item_indices[:MAX_INSPECT_ITEMS]
        if len(item_indices) > MAX_INSPECT_ITEMS:
            logger.debug(
                "Inspect limited to %d items (requested %d)",
                MAX_INSPECT_ITEMS,
                len(item_indices),
            )

        results = {}
        valid_count = 0

        for idx in indices:
            if 0 <= idx < len(self.items):
                results[str(idx)] = self.items[idx]
                valid_count += 1
            else:
                results[str(idx)] = (
                    f"[ERROR] Index {idx} out of range. "
                    f"Valid range: 0-{len(self.items) - 1}"
                )

        return {
            "success": True,
            "total_items": len(self.items),
            "requested_indices": len(item_indices),
            "valid_indices": valid_count,
            "inspected": results,
        }

    def _set_schema(self, fields: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Store the schema field definitions with optional rich metadata.

        Args:
            fields: List of field dicts with required keys 'name', 'description',
                'field_type', and optional rich metadata keys: 'label', 'fieldType',
                'required', 'placeholder', 'options', 'accept', 'multiple'.

        Returns:
            Dict with success status and field summary.
        """
        if not fields:
            return {
                "success": False,
                "error": "No fields provided. Schema must have at least one field.",
            }

        # Validate each field
        for i, field in enumerate(fields):
            if not isinstance(field, dict):
                return {
                    "success": False,
                    "error": f"Field {i} is not a dict: {type(field).__name__}",
                }

            required_keys = {"name", "description", "field_type"}
            missing = required_keys - set(field.keys())
            if missing:
                return {
                    "success": False,
                    "error": f"Field {i} missing required keys: {missing}",
                }

            # Validate required field values
            name = field["name"]
            if not name or len(name) > MAX_FIELD_NAME_LENGTH:
                return {
                    "success": False,
                    "error": (
                        f"Field {i} name invalid: "
                        f"must be 1-{MAX_FIELD_NAME_LENGTH} chars, got {len(name)}"
                    ),
                }

            desc = field["description"]
            if not desc or len(desc) > MAX_FIELD_DESC_LENGTH:
                return {
                    "success": False,
                    "error": (
                        f"Field {i} description invalid: "
                        f"must be 1-{MAX_FIELD_DESC_LENGTH} chars, got {len(desc)}"
                    ),
                }

            field_type = field["field_type"]
            allowed_types = {"string", "number", "boolean", "list"}
            if field_type not in allowed_types:
                return {
                    "success": False,
                    "error": (
                        f"Field {i} has invalid field_type '{field_type}'. "
                        f"Must be one of: {allowed_types}"
                    ),
                }

            # Validate optional rich metadata keys (if present)
            if "label" in field:
                label = field["label"]
                if not isinstance(label, str) or len(label) > MAX_FIELD_NAME_LENGTH:
                    return {
                        "success": False,
                        "error": (
                            f"Field {i} has invalid 'label': "
                            f"must be string with ≤{MAX_FIELD_NAME_LENGTH} chars"
                        ),
                    }

            if "fieldType" in field:
                ui_type = field["fieldType"]
                allowed_ui_types = {
                    "text", "textarea", "number", "date", "datetime",
                    "select", "multiselect", "radio", "checkbox", "checkboxGroup", "file"
                }
                if ui_type not in allowed_ui_types:
                    return {
                        "success": False,
                        "error": (
                            f"Field {i} has invalid 'fieldType' '{ui_type}'. "
                            f"Must be one of: {allowed_ui_types}"
                        ),
                    }

            if "placeholder" in field:
                placeholder = field["placeholder"]
                if not isinstance(placeholder, str):
                    return {
                        "success": False,
                        "error": f"Field {i} 'placeholder' must be string, got {type(placeholder).__name__}",
                    }
                if len(placeholder) > 200:
                    return {
                        "success": False,
                        "error": f"Field {i} 'placeholder' too long: {len(placeholder)} chars, max 200",
                    }

            if "required" in field:
                if not isinstance(field["required"], bool):
                    return {
                        "success": False,
                        "error": f"Field {i} 'required' must be boolean, got {type(field['required']).__name__}",
                    }

            if "options" in field:
                options = field["options"]
                if not isinstance(options, list):
                    return {
                        "success": False,
                        "error": f"Field {i} 'options' must be array, got {type(options).__name__}",
                    }
                for j, opt in enumerate(options):
                    if not isinstance(opt, dict) or "label" not in opt or "value" not in opt:
                        return {
                            "success": False,
                            "error": (
                                f"Field {i} option {j} must be dict with 'label' and 'value' keys"
                            ),
                        }

            if "accept" in field:
                accept = field["accept"]
                if not isinstance(accept, list):
                    return {
                        "success": False,
                        "error": f"Field {i} 'accept' must be array, got {type(accept).__name__}",
                    }

            if "multiple" in field:
                if not isinstance(field["multiple"], bool):
                    return {
                        "success": False,
                        "error": f"Field {i} 'multiple' must be boolean, got {type(field['multiple']).__name__}",
                    }

        self.schema_fields = fields
        field_names = [f["name"] for f in fields]

        # Count how many fields have rich metadata
        rich_fields = sum(
            1 for f in fields
            if any(k in f for k in ["label", "fieldType", "required", "placeholder", "options", "accept", "multiple"])
        )

        logger.debug(
            "Schema set with %d fields: %s (%d with rich metadata)",
            len(fields),
            field_names,
            rich_fields,
        )

        return {
            "success": True,
            "field_count": len(fields),
            "field_names": field_names,
            "rich_metadata_count": rich_fields,
        }

    def _identify_sections(self, sections: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Store section definitions that group items logically.

        Args:
            sections: List of section dicts with 'sectionId', 'title',
                'startItemIndex', 'endItemIndex' keys.

        Returns:
            Dict with success status and section summary.
        """
        if not self.items:
            return {
                "success": False,
                "error": "No items available. Call try_split_pattern first.",
            }

        if not sections:
            return {
                "success": False,
                "error": "No sections provided. Must define at least one section.",
            }

        if len(sections) > MAX_SECTIONS:
            return {
                "success": False,
                "error": f"Too many sections ({len(sections)}). Max {MAX_SECTIONS} sections allowed.",
            }

        # Validate each section
        total_items = len(self.items)
        used_items = set()

        for i, section in enumerate(sections):
            if not isinstance(section, dict):
                return {
                    "success": False,
                    "error": f"Section {i} is not a dict: {type(section).__name__}",
                }

            required = {"sectionId", "title", "startItemIndex", "endItemIndex"}
            missing = required - set(section.keys())
            if missing:
                return {
                    "success": False,
                    "error": f"Section {i} missing keys: {missing}",
                }

            # Validate section values
            section_id = section["sectionId"]
            if not section_id or not isinstance(section_id, str):
                return {
                    "success": False,
                    "error": f"Section {i} has invalid sectionId: must be non-empty string",
                }

            title = section["title"]
            if not title or not isinstance(title, str):
                return {
                    "success": False,
                    "error": f"Section {i} has invalid title: must be non-empty string",
                }

            if len(title) > MAX_SECTION_TITLE_LENGTH:
                return {
                    "success": False,
                    "error": (
                        f"Section {i} title too long: "
                        f"{len(title)} chars, max {MAX_SECTION_TITLE_LENGTH}"
                    ),
                }

            start_idx = section["startItemIndex"]
            end_idx = section["endItemIndex"]

            if not isinstance(start_idx, int) or not isinstance(end_idx, int):
                return {
                    "success": False,
                    "error": f"Section {i} has non-integer indices: start={start_idx}, end={end_idx}",
                }

            if start_idx < 0 or start_idx >= total_items:
                return {
                    "success": False,
                    "error": (
                        f"Section {i} startItemIndex {start_idx} out of range. "
                        f"Valid range: 0-{total_items - 1}"
                    ),
                }

            if end_idx < 0 or end_idx >= total_items:
                return {
                    "success": False,
                    "error": (
                        f"Section {i} endItemIndex {end_idx} out of range. "
                        f"Valid range: 0-{total_items - 1}"
                    ),
                }

            if start_idx > end_idx:
                return {
                    "success": False,
                    "error": (
                        f"Section {i} has startItemIndex ({start_idx}) > "
                        f"endItemIndex ({end_idx})"
                    ),
                }

            # Track item coverage
            for item_idx in range(start_idx, end_idx + 1):
                if item_idx in used_items:
                    return {
                        "success": False,
                        "error": (
                            f"Section {i} overlaps: item {item_idx} already "
                            f"assigned to another section"
                        ),
                    }
                used_items.add(item_idx)

        # Check if all items are covered
        if len(used_items) < total_items:
            missing = set(range(total_items)) - used_items
            missing_list = sorted(list(missing))[:10]  # Show first 10
            return {
                "success": False,
                "error": (
                    f"Not all items are covered by sections. "
                    f"Missing items: {missing_list}"
                    + (f" ... and {len(missing) - 10} more" if len(missing) > 10 else "")
                ),
            }

        self.sections = sections
        section_summary = [
            f"  [{s['sectionId']}] {s['title']} (items {s['startItemIndex']}-{s['endItemIndex']})"
            for s in sections
        ]

        logger.debug("Sections identified: %d sections covering %d items", len(sections), total_items)

        return {
            "success": True,
            "section_count": len(sections),
            "total_items_covered": total_items,
            "sections_summary": "\n".join(section_summary),
        }


# ──────────────────────────────────────────────────────────────────────
# Agentic loop
# ──────────────────────────────────────────────────────────────────────

def run_checklist_agent(
    llm: LLMClient,
    markdown: str,
    images: Optional[List[str]] = None,
    on_tool_call: Optional[Callable[[str, Dict, str], None]] = None,
    max_iterations: int = MAX_ITERATIONS,
) -> ChecklistToolExecutor:
    """Run the agentic tool-calling loop for checklist analysis.

    Args:
        llm: LLMClient instance (uses llm.client and llm.model directly).
        markdown: Full document markdown text.
        images: Optional base64-encoded page images for visual context.
        on_tool_call: Optional callback(tool_name, args, result_json_str)
            invoked after each tool execution. Useful for UI progress.
        max_iterations: Safety limit on LLM round-trips.

    Returns:
        ChecklistToolExecutor with .checklist_md, .items, and .schema_fields
        populated by the agent's tool calls.

    Raises:
        ValueError: If the agent finishes without completing all required
            steps (boundaries, split, schema).
    """
    executor = ChecklistToolExecutor(markdown)

    # Build system prompt (add image note if applicable)
    system_content = SYSTEM_PROMPT
    if images:
        system_content += (
            "\n\nSample page images from the original PDF are included "
            "alongside the text for visual reference. Use them to better "
            "understand the document layout, column structure, checkboxes, "
            "and other visual elements that may not be fully captured in markdown."
        )

    # Build user message
    user_text = (
        f"Here is a checklist document converted to markdown "
        f"({executor.total_lines} lines, {len(markdown):,} characters).\n\n"
        f"Please analyze it using your tools. Start by previewing the "
        f"first ~50 lines to understand the document structure, then "
        f"preview the middle and end regions."
    )
    user_content = build_multimodal_content(user_text, images)

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
    ]

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        logger.info("Agent iteration %d/%d", iteration, max_iterations)

        response = llm.client.chat.completions.create(
            model=llm.model,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0,
        )

        msg = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        logger.info(
            "Finish reason: %s, tool_calls: %s",
            finish_reason,
            bool(msg.tool_calls),
        )

        # Exit condition: LLM decided to stop (no more tool calls)
        if finish_reason == "stop" or not msg.tool_calls:
            logger.info("Agent finished after %d iterations", iteration)
            break

        # Append assistant message with tool_calls to the conversation
        messages.append(
            {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
        )

        # Execute each tool call and append results
        for tc in msg.tool_calls:
            tool_name = tc.function.name
            tool_args = json.loads(tc.function.arguments)

            result_str = executor.execute(tool_name, tool_args)

            logger.info(
                "Tool: %s(%s) → %s",
                tool_name,
                json.dumps(tool_args),
                result_str[:200],
            )

            if on_tool_call:
                on_tool_call(tool_name, tool_args, result_str)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result_str,
                }
            )
    else:
        logger.warning("Agent hit max iterations (%d)", max_iterations)

    # ── Validate completeness ──
    errors = []
    if not executor.checklist_md:
        errors.append(
            "Agent did not set checklist boundaries. "
            "The agent must call set_checklist_boundaries to mark the "
            "start and end of the checklist section."
        )
    if not executor.items or len(executor.items) < MIN_ITEMS_REQUIRED:
        errors.append(
            f"Agent did not produce a valid split. "
            f"Got {len(executor.items) if executor.items else 0} items, "
            f"need ≥{MIN_ITEMS_REQUIRED}. The agent must call try_split_pattern "
            f"with a pattern that produces multiple items."
        )
    if not executor.schema_fields:
        errors.append(
            "Agent did not define a schema. "
            "The agent must call set_schema to define the field structure "
            "for checklist items."
        )

    if errors:
        error_msg = (
            f"Agent exploration incomplete after {iteration} iterations. "
            f"Missing steps:\n" + "\n".join(f"  - {e}" for e in errors)
        )
        logger.error(error_msg)
        raise AgentIncompleteError(error_msg)

    logger.info(
        "Agent completed successfully: %d items, %d schema fields, %d iterations",
        len(executor.items),
        len(executor.schema_fields),
        iteration,
    )
    return executor
