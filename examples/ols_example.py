"""
OLS regression example using statsmodels, with Claude interpreting the results.

Generates synthetic data, fits an OLS model, then asks Claude to explain
the output in plain language.
"""

import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import anthropic


def generate_data(n: int = 100, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(5, 2, n)
    noise = rng.normal(0, 1, n)
    y = 3.0 + 2.5 * x1 - 1.2 * x2 + noise
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


def run_ols(df: pd.DataFrame) -> sm.regression.linear_model.RegressionResultsWrapper:
    X = sm.add_constant(df[["x1", "x2"]])
    model = sm.OLS(df["y"], X)
    return model.fit()


def interpret_with_claude(summary_text: str) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return "(Set ANTHROPIC_API_KEY to get Claude's interpretation.)"

    client = anthropic.Anthropic(api_key=api_key)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        messages=[
            {
                "role": "user",
                "content": (
                    "You are a statistics tutor. Interpret the following OLS regression "
                    "summary in plain English for a student who is new to regression analysis. "
                    "Focus on the coefficients, R-squared, and p-values.\n\n"
                    f"```\n{summary_text}\n```"
                ),
            }
        ],
    )
    return message.content[0].text


def main():
    df = generate_data()
    results = run_ols(df)

    summary = results.summary().as_text()
    print(summary)
    print("\n--- Claude's Interpretation ---")
    print(interpret_with_claude(summary))


if __name__ == "__main__":
    main()
