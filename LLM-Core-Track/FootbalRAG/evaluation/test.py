import json
from pathlib import Path
from pydantic import BaseModel, Field

TEST_FILE = str(Path(__file__).parent / "tests.jsonl")


class TestQuestion(BaseModel):
    """A test question for the Text-to-SQL football bot."""

    question: str = Field(description="The question to ask the bot")
    reference_answer: str = Field(description="The correct answer, computed from the data")
    category: str = Field(description="Question category (e.g., superlative, numerical, aggregation)")


def load_tests() -> list[TestQuestion]:
    """Load test questions from the JSONL file."""
    tests = []
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tests.append(TestQuestion(**json.loads(line)))
    return tests


if __name__ == "__main__":
    tests = load_tests()
    print(f"Loaded {len(tests)} tests")
    for t in tests:
        print(f"  [{t.category}] {t.question}")
