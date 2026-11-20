from pydantic import BaseModel

from typing import Any, Literal


class ParamSpec(BaseModel):
    type: Literal["number", "integer", "string", "boolean"]


class FunctionDef(BaseModel):
    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ParamSpec


class PromptItem(BaseModel):
    prompt: str


class FunctionCall(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]
