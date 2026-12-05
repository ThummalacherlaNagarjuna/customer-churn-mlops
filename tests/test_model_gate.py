import json
from src.model_gate import promote_if_better

def test_first_candidate_is_promoted(tmp_path):
    candidate_model = tmp_path / "candidate.joblib"
    candidate_model.write_bytes(b"model")
    candidate_json = tmp_path / "candidate.json"
    candidate_json.write_text(json.dumps({"metrics": {"pr_auc": 0.7}}))
    assert promote_if_better(
        str(candidate_json), str(tmp_path / "production.json"),
        str(candidate_model), str(tmp_path / "production.joblib")
    )
