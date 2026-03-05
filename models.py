"""Data models for checklist extraction pipeline.

This module defines Pydantic models used for structured data validation
and schema discovery during the checklist extraction process.
"""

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
