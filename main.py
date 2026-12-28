from json_loader import FunctionDefinition, json_loader
from prompt_loader import PromptSpec, prompt_loader


FUNCTIONS_PATH: str = "./data/input/functions_definition.json"
PROMPTS_PATH: str = "./data/input/function_calling_tests.json"


def main() -> None:
    """Load function definitions and prompts."""
    functions: list[FunctionDefinition] = json_loader(FUNCTIONS_PATH)
    prompts: list[PromptSpec] = prompt_loader(PROMPTS_PATH)
    print(f"Loaded {len(functions)} functions and {len(prompts)} prompts")


if __name__ == "__main__":
    main()
