"""Pydantic models for the input files and the generated calls."""

from pydantic import BaseModel

from typing import Any, Literal


class ParamSpec(BaseModel):
    """Type of a function parameter or of a return value.

    Attributes:
        type: One of ``number``, ``integer``, ``string`` or ``boolean``.
    """

    type: Literal["number", "integer", "string", "boolean"]


class FunctionDef(BaseModel):
    """Definition of a function that the model can choose to call.

    Attributes:
        name: Name of the function.
        description: What the function does, shown to the model.
        parameters: Parameter name to type, in call order.
        returns: Type of the return value.
    """

    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ParamSpec


class PromptItem(BaseModel):
    """One natural-language request from the input file.

    Attributes:
        prompt: The request text.
    """

    prompt: str


class FunctionCall(BaseModel):
    """A generated function call, one entry of the output file.

    Attributes:
        prompt: The original request.
        name: Name of the chosen function.
        parameters: Parsed argument values by parameter name.
    """

    prompt: str
    name: str
    parameters: dict[str, Any]
