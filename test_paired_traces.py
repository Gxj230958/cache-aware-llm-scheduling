import pytest
from pathlib import Path
from build_paired_traces import paired


@pytest.mark.parametrize("seed", range(8))
def test_matched_factor_levels(seed):
    traces = dict(paired(seed, Path("workloads")))
    controls = None
    for trace in traces.values():
        rows = trace["requests"]
        lengths = {
            r["request_id"]: (r["user"], len(r["prompt_token_ids"]), r["max_tokens"])
            for r in rows
        }
        if controls is None:
            controls = lengths
        assert lengths == controls
        assert len(lengths) == 16
        assert sum(r["shared_prefix"] for r in rows) == 8 * trace["shared"]
        for user in range(4):
            prompts = [
                r["prompt_token_ids"][:-32] for r in rows if r["user"] == str(user)
            ]
            reused = trace["shared"] and (user + seed // 4) % 4 in (0, 2)
            assert len({tuple(prefix) for prefix in prompts}) == (1 if reused else 4)
