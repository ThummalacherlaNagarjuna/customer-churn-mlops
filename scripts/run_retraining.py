import os

from pipeline.retraining_pipeline import run_retraining


if __name__ == "__main__":
    result = run_retraining()

    promoted = bool(result.get("promoted", False))

    # Send promotion status to GitHub Actions.
    github_output = os.getenv("GITHUB_OUTPUT")

    if github_output:
        with open(github_output, "a", encoding="utf-8") as file:
            file.write(f"promoted={str(promoted).lower()}\n")

    print("Retraining result:", result)
    print("Model promoted:", promoted)