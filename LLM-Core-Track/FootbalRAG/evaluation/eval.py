"""LLM-as-a-judge evaluation for the Text-to-SQL football bot."""
import sys
from pydantic import BaseModel, Field
from litellm import completion
from dotenv import load_dotenv

from evaluation.test import TestQuestion, load_tests
from implementation.answer import answer_question

load_dotenv(override=True)

MODEL = "openai/gpt-6-luna"


class AnswerEval(BaseModel):
    """LLM-as-a-judge scores for a single answer."""

    feedback: str = Field(description="Concise feedback comparing the answer to the reference answer")
    accuracy: float = Field(description="Factual correctness vs reference, 1 (wrong) to 5 (perfect). Any wrong answer scores 1.")
    completeness: float = Field(description="Covers all info from the reference answer, 1 to 5. Only 5 if fully complete.")
    relevance: float = Field(description="Directly answers the question with no extra info, 1 to 5. Only 5 if perfectly relevant.")


def evaluate(question: str, generated_answer: str, reference_answer: str) -> AnswerEval:
    """Judge one generated answer against the reference answer."""
    system_prompt = (
        "You are an expert evaluator assessing the quality of answers. "
        "Evaluate the generated answer by comparing it to the reference answer. "
        "Only give 5/5 scores for perfect answers. If the answer is factually wrong, accuracy must be 1."
    )
    user_prompt = f"""Question:
{question}

Generated Answer:
{generated_answer}

Reference Answer:
{reference_answer}

Evaluate on three dimensions and give short feedback:
1. Accuracy: factual correctness vs the reference answer.
2. Completeness: covers all information from the reference answer.
3. Relevance: directly answers the question with no extra info.
Score each from 1 (very poor) to 5 (ideal)."""
    resp = completion(
        model=MODEL,
        extra_body={"reasoning_effort": "none"},
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format=AnswerEval,
    )
    return AnswerEval.model_validate_json(resp.choices[0].message.content)


def evaluate_answer(test: TestQuestion) -> tuple[AnswerEval, str]:
    """Run the bot on a test question and judge its answer."""
    generated_answer, _sql, _df, _related = answer_question(test.question)
    result = evaluate(test.question, generated_answer, test.reference_answer)
    return result, generated_answer


def evaluate_all_answers():
    """Generator over all tests: yields (test, AnswerEval, progress)."""
    tests = load_tests()
    total = len(tests)
    for index, test in enumerate(tests):
        result, _ = evaluate_answer(test)
        yield test, result, (index + 1) / total


def run_cli_evaluation(test_number: int):
    tests = load_tests()
    if test_number < 0 or test_number >= len(tests):
        print(f"Error: test number must be between 0 and {len(tests) - 1}")
        sys.exit(1)
    test = tests[test_number]
    result, generated_answer = evaluate_answer(test)
    print(f"\nQuestion:  {test.question}")
    print(f"Reference: {test.reference_answer}")
    print(f"Generated: {generated_answer}")
    print(f"\nFeedback: {result.feedback}")
    print(f"Accuracy:     {result.accuracy:.1f}/5")
    print(f"Completeness: {result.completeness:.1f}/5")
    print(f"Relevance:    {result.relevance:.1f}/5")


def main():
    if len(sys.argv) != 2:
        print("Usage: uv run -m evaluation.eval <test_number>")
        sys.exit(1)
    try:
        test_number = int(sys.argv[1])
    except ValueError:
        print("Error: test number must be an integer")
        sys.exit(1)
    run_cli_evaluation(test_number)


if __name__ == "__main__":
    main()
