"""Entry point for call-me-maybe."""
from llm_sdk import Small_LLM_Model


def main() -> None:
    """Load the model and run a quick test."""
    model = Small_LLM_Model()
    ids = model.encode("What is the sum of 2 and 3?")
    print(ids)
    print(model.get_path_to_vocab_file())


if __name__ == "__main__":
    main()