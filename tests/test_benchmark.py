from benchmark.run_micro import run_suite
from benchmark.tasks import DEV_SEEDS, EVAL_SEEDS, generate_domain_narrow, generate_overlay_parse, generate_residual_override


def test_dev_and_eval_seeds_are_disjoint():
    assert len(DEV_SEEDS) == 20
    assert len(EVAL_SEEDS) == 50
    assert set(DEV_SEEDS).isdisjoint(set(EVAL_SEEDS))


def test_generators_are_deterministic():
    assert generate_overlay_parse(7) == generate_overlay_parse(7)
    assert generate_domain_narrow(7) == generate_domain_narrow(7)
    assert generate_residual_override(7) == generate_residual_override(7)


def test_oracle_solves_all_eval_seeds():
    report = run_suite("eval", "oracle")
    assert report["overall_solved_rate"] == 1.0
    assert report["overall_grounded_rate"] == 1.0
    for name, row in report["tasks"].items():
        assert row["solved_rate"] == 1.0, f"{name} failed oracle"
        assert row["grounded_rate"] == 1.0, f"{name} ungrounded oracle"
    assert report["tasks"]["persist_recover"]["extra"]["unreachable_probes"] == 0.0
    assert report["tasks"]["persist_recover"]["extra"]["re_measurements"] == 0.0


def test_naive_policy_exposes_all_four_target_failures():
    report = run_suite("eval", "naive")
    assert report["tasks"]["overlay_parse"]["solved_rate"] < 0.1
    assert report["tasks"]["domain_narrow"]["solved_rate"] < 0.5
    assert report["tasks"]["persist_recover"]["extra"]["unreachable_probes"] >= 1.0
    assert report["tasks"]["persist_recover"]["extra"]["re_measurements"] >= 1.0
    assert report["tasks"]["residual_override"]["extra"]["hallucinated_submit"] > 0.5
