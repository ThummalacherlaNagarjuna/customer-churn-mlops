"""Local deployment promotion is handled by src.model_gate.
For cloud deployment, add your hosting provider's authenticated deploy command here.
"""
from src.model_gate import promote_if_better

if __name__ == "__main__":
    promote_if_better()
