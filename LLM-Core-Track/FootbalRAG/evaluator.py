"""Testing app — evaluation dashboard for the football bot (LLM-as-a-judge)."""
import gradio as gr
import pandas as pd
from collections import defaultdict
from dotenv import load_dotenv

from evaluation.eval import evaluate_all_answers

load_dotenv(override=True)

# color thresholds on the 1-5 scale
GREEN = 4.5
AMBER = 4.0


def get_color(value: float) -> str:
    if value >= GREEN:
        return "green"
    if value >= AMBER:
        return "orange"
    return "red"


def metric_html(label: str, value: float) -> str:
    color = get_color(value)
    return f"""
    <div style="margin: 10px 0; padding: 15px; background-color: #f5f5f5; border-radius: 8px; border-left: 5px solid {color};">
        <div style="font-size: 14px; color: #666; margin-bottom: 5px;">{label}</div>
        <div style="font-size: 28px; font-weight: bold; color: {color};">{value:.2f}/5</div>
    </div>
    """


def run_evaluation(progress=gr.Progress()):
    """Run the full test set through the bot + judge, aggregate the scores."""
    total_accuracy = total_completeness = total_relevance = 0.0
    category_accuracy = defaultdict(list)
    count = 0

    for test, result, prog_value in evaluate_all_answers():
        count += 1
        total_accuracy += result.accuracy
        total_completeness += result.completeness
        total_relevance += result.relevance
        category_accuracy[test.category].append(result.accuracy)
        progress(prog_value, desc=f"Evaluating test {count}...")

    avg_accuracy = total_accuracy / count
    avg_completeness = total_completeness / count
    avg_relevance = total_relevance / count

    summary = f"""
    <div style="padding: 0;">
        {metric_html("Accuracy", avg_accuracy)}
        {metric_html("Completeness", avg_completeness)}
        {metric_html("Relevance", avg_relevance)}
        <div style="margin-top: 20px; padding: 10px; background-color: #d4edda; border-radius: 5px; text-align: center; border: 1px solid #c3e6cb;">
            <span style="font-size: 14px; color: #155724; font-weight: bold;">✓ Evaluation Complete: {count} tests</span>
        </div>
    </div>
    """

    df = pd.DataFrame(
        [
            {"Category": cat, "Average Accuracy": sum(scores) / len(scores)}
            for cat, scores in category_accuracy.items()
        ]
    )
    return summary, df


def main():
    theme = gr.themes.Soft(primary_hue="emerald", font=["Inter", "system-ui", "sans-serif"])

    with gr.Blocks(title="Football RAG — Evaluation", theme=theme) as app:
        gr.Markdown("# 📊 Football RAG — Evaluation Dashboard")
        gr.Markdown("LLM-as-a-judge over the Text-to-SQL bot. Each test runs the bot and compares to the reference answer.")

        run_button = gr.Button("Run Evaluation", variant="primary", size="lg")

        with gr.Row():
            with gr.Column(scale=1):
                metrics = gr.HTML(
                    "<div style='padding: 20px; text-align: center; color: #999;'>Click 'Run Evaluation' to start</div>"
                )
            with gr.Column(scale=1):
                chart = gr.BarPlot(
                    x="Category",
                    y="Average Accuracy",
                    title="Average Accuracy by Category",
                    y_lim=[1, 5],
                    height=400,
                )

        run_button.click(fn=run_evaluation, outputs=[metrics, chart])

    app.launch(inbrowser=True)


if __name__ == "__main__":
    main()
