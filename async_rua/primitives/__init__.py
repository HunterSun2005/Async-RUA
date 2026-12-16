"""Structured control primitive specifications and validation for Async-RUA v1.0."""

from .library import (
    PRIMITIVE_REGISTRY,
    SAFE_X_RANGE,
    SAFE_Y_RANGE,
    SAFE_Z_RANGE,
    PrimitiveArgSpec,
    PrimitiveSpec,
    infer_command_tier,
    make_command,
    render_primitives_doc,
    validate_primitive_args,
)

__all__ = [
    "PRIMITIVE_REGISTRY",
    "PrimitiveArgSpec",
    "PrimitiveSpec",
    "SAFE_X_RANGE",
    "SAFE_Y_RANGE",
    "SAFE_Z_RANGE",
    "infer_command_tier",
    "make_command",
    "render_primitives_doc",
    "validate_primitive_args",
]
