from src.train import train
from src.model_gate import promote_if_better

def run_training():
    result = train()
    promoted = promote_if_better()
    return {"training": result, "promoted": promoted}

if __name__ == "__main__":
    run_training()
