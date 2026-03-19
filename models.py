"""Data models for checklist extraction pipeline.

This module defines Pydantic models used for structured data validation
and schema discovery during the checklist extraction process.
"""

from typing import List, Optional, Literal, Union
from pydantic import BaseModel, Field, field_validator


class FieldDefinition(BaseModel):
    """Schema field definition for a checklist item property.

    Represents a single field (column/attribute) discovered in checklist items,
    such as item_number, question, status, remarks, etc.

    Attributes:
        name: Field identifier in snake_case format.
        description: Human-readable explanation of what this field represents.
        field_type: Data type classification for extraction ('string', 'number',
            'boolean', or 'list').

    Examples:
        >>> field = FieldDefinition(
        ...     name="item_number",
        ...     description="Sequential checklist item identifier",
        ...     field_type="string"
        ... )
        >>> field.name
        'item_number'

    Raises:
        ValidationError: If name is not snake_case, field_type is invalid,
            or any required field is missing.
    """

    name: str = Field(
        ...,
        description="Field name in snake_case (e.g., 'item_number', 'description')",
        min_length=1,
        max_length=100,
    )
    description: str = Field(
        ...,
        description="What this field represents in the checklist",
        min_length=1,
        max_length=500,
    )
    field_type: str = Field(
        ...,
        description="Data type: 'string', 'number', 'boolean', or 'list'",
    )

    @field_validator("name")
    @classmethod
    def validate_snake_case(cls, v: str) -> str:
        """Ensure field name follows snake_case convention."""
        if not v:
            raise ValueError("Field name cannot be empty")

        # Basic snake_case check: lowercase letters, numbers, underscores only
        if not all(c.islower() or c.isdigit() or c == "_" for c in v):
            raise ValueError(
                f"Field name '{v}' must be snake_case "
                "(lowercase letters, numbers, underscores only)"
            )

        # Must start with a letter
        if not v[0].isalpha():
            raise ValueError(f"Field name '{v}' must start with a letter")

        # No consecutive underscores
        if "__" in v:
            raise ValueError(f"Field name '{v}' cannot contain consecutive underscores")

        # No leading/trailing underscores
        if v.startswith("_") or v.endswith("_"):
            raise ValueError(
                f"Field name '{v}' cannot start or end with underscore"
            )

        return v

    @field_validator("field_type")
    @classmethod
    def validate_field_type(cls, v: str) -> str:
        """Ensure field_type is one of the allowed values."""
        allowed = {"string", "number", "boolean", "list"}
        if v not in allowed:
            raise ValueError(
                f"field_type must be one of {allowed}, got '{v}'"
            )
        return v

    def __str__(self) -> str:
        """Human-readable representation."""
        return f"{self.name} ({self.field_type}): {self.description}"

    def to_dict(self) -> dict:
        """Export as plain dictionary for JSON serialization."""
        return {
            "name": self.name,
            "description": self.description,
            "field_type": self.field_type,
        }


# ──────────────────────────────────────────────────────────────────────
# UI-facing field definition models (for final output)
# ──────────────────────────────────────────────────────────────────────

class OptionDefinition(BaseModel):
    """Option for select, radio, multiselect, or checkboxGroup fields."""
    label: str = Field(..., description="Human-readable option label")
    value: str = Field(..., description="Value to store when selected")


class ChecklistFieldMetadata(BaseModel):
    """UI-facing field definition for dynamic form rendering.

    This represents a single form field in the checklist template.
    Each field describes what data to collect, not the collected data itself.

    The output strictly matches the frontend schema requirements with only
    UI-facing keys (no internal keys like 'name', 'description', 'field_type').
    """

    label: str = Field(..., description="Human-readable field label", min_length=1, max_length=200)

    fieldType: Literal[
        "text", "textarea", "number", "date", "datetime",
        "select", "multiselect", "radio", "checkbox", "checkboxGroup", "file"
    ] = Field(..., description="UI component type")

    required: bool = Field(default=False, description="Whether this field is mandatory")

    placeholder: Optional[str] = Field(None, description="Hint text for text/textarea fields", max_length=200)

    options: Optional[List[OptionDefinition]] = Field(
        None,
        description="Available options for select/radio/multiselect/checkboxGroup fields"
    )

    accept: Optional[List[str]] = Field(
        None,
        description="Accepted MIME types for file uploads (e.g., ['image/png', 'application/pdf'])"
    )

    multiple: Optional[bool] = Field(
        None,
        description="Whether file upload accepts multiple files"
    )

    value: Union[str, int, float, bool, List, None] = Field(
        default=None,
        description="Default/empty value for the field (depends on fieldType)"
    )

    @field_validator("options")
    @classmethod
    def validate_options(cls, v, info):
        """Ensure options are provided for field types that require them."""
        if v is not None and len(v) == 0:
            raise ValueError("If options are provided, the list cannot be empty")
        return v

    @field_validator("accept")
    @classmethod
    def validate_accept(cls, v):
        """Validate MIME types in accept list."""
        if v is not None:
            for mime_type in v:
                if not isinstance(mime_type, str) or "/" not in mime_type:
                    raise ValueError(f"Invalid MIME type: {mime_type}")
        return v


class BatchFieldExtractionResult(BaseModel):
    """Result from extracting field metadata for a batch of checklist items."""
    items: List[ChecklistFieldMetadata] = Field(..., description="Extracted field definitions")
