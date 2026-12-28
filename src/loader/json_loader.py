import json
from pathlib import Path
from typing import Any, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

JsonType = Literal["number", "integer", "string", "boolean"]


class ParamSpec(BaseModel):
    """Type specification of a single function parameter."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    param_type: JsonType = Field(
        alias="type",
        description="The JSON data type the parameter value can take.",
    )


class ReturnSpec(BaseModel):
    """Type specification of a function's return value."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    return_type: JsonType = Field(
        alias="type",
        description="The JSON data type the function returns.",
    )


class FunctionDefinition(BaseModel):
    """One callable function as described in functions_definition.json."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    parameters: dict[str, ParamSpec]
    returns: ReturnSpec

    @field_validator("name")
    @classmethod
    def name_not_empty(cls, value: str) -> str:
        """Reject empty or whitespace-only function names."""
        if not value.strip():
            raise ValueError("Function name cannot be empty.")
        return value


def json_loader(path: str | Path) -> list[FunctionDefinition]:
    
    filepath: Path = Path(path).expanduser()

    try:
        with open(filepath, encoding="utf-8") as file:
            json_raw: Any = json.load(file)
    except FileNotFoundError:
        raise ValueError(
            f"Filepath: {filepath} is not valid or doesn't exist"
        ) from None
    except json.JSONDecodeError as error:
        raise ValueError(
            f"{filepath} contains invalid JSON format\n"
            f"Error message: {error.msg}\n"
            f"Error occurred at: {error.lineno}, {error.colno}"
        ) from None
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{filepath} has invalid utf-8 encoding\n"
            f"Error message: {error.reason}"
        ) from None

    if not isinstance(json_raw, list):
        raise ValueError(f"{filepath}: top level must be a JSON list")
    if not json_raw:
        raise ValueError(f"{filepath}: JSON list is empty")

    definitions: list[FunctionDefinition] = []
    for index, item in enumerate(json_raw):
        try:
            definitions.append(FunctionDefinition.model_validate(item))
        except ValidationError as error:
            raise ValueError(
                f"Validation error in {filepath}:\n"
                f"check data at index {index}:\n{error}"
            ) from None

    return definitions


PATH_FUNC_DEF: str = "./data/input/functions_definition.json"

class PromptSpec(BaseModel):

    prompt: str = Field(
            alias = "prompt",
            Description = "Prompted String in natural english language"
            )


def prompt_loader(path: str | Path) -> list[dict]:

    filepath: str = Path(path).expanduser() 
    try:
        with open(filepath, encoding = "utf-8") as file:
            json_raw = json.load(file)

    except FileNotFoundError:
        raise ValueError(
                f"Filepath: {filepath} is not valid or the filepath doesn't exist"
                ) from None
    except json.JSONDecodeError as error:
        raise ValueError(
                f"{filepath} contains invalid JSON format\n" +
                f"Error message: {error.msg}\n"
                f"Error occurred at: {error.lineno}, {error.colno}"
                ) from None
    except UnicodeDecodeError as error:
        raise ValueError(
                f"A unicode Error occurred. {filepath} has invalid utf-8 encoding\n" +
                f"Error message: {error.strerror}"
                ) from None

    if not json_raw:
        raise ValueError(
                "json file is empty"
                ) from None

    if not isinstance(json_raw, list):
        raise ValueError(
                "JSON data is not invalid boss"
                ) from None

    Prompt_list: list[PromptSpec] = []

    for index, item in enumerate(json_raw):
        try:
            Prompt_list.append(PromptSpec.model_validate(item))
        except ValidationError as error:
            raise ValueError(
                    f"Validation Error occurred in {filepath}:\n" +
                    f"check data at index {index} with {error}\n"
                    ) from None
    return Prompt_list
    

def main() -> None:
    """Quick manual test of the loader."""
    print("---------------- Testing the json loader ----------------\n")
    print(f"filepath: {PATH_FUNC_DEF}\n")

    definitions: list[FunctionDefinition] = json_loader(PATH_FUNC_DEF)

    for fn in definitions:
        print(f"{fn}\n")

    print("---------------- As list of dicts ----------------\n")
    as_dicts: list[dict[str, Any]] = [
        fn.model_dump(by_alias=True) for fn in definitions
    ]
    print(json.dumps(as_dicts, indent=2))

    print("\n---------------- Lookup by name ----------------\n")
    by_name: dict[str, FunctionDefinition] = {
        fn.name: fn for fn in definitions
    }
    print(by_name["fn_add_numbers"].parameters["a"].param_type)


if __name__ == "__main__":
    main()
