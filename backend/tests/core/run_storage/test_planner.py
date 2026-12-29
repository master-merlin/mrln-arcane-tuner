"""The checkpoint retention planner: pure, no disk.

Expected delete sets are written out by hand from the preset rules, never
computed by the planner under test.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from app.core.run_storage.planner import (
    PRESETS,
    SELECTED,
    CleanupPlan,
    PresetUnavailable,
    RunItem,
    Score,
    nearest_scores,
    plan_cleanup,
    preset_availability,
)


def _state(step: int, size: int = 1000) -> RunItem:
    return RunItem(f"checkpoint-{step:06d}", "state", step, False, size)


def _weights(step: int, size: int = 100) -> RunItem:
    return RunItem(f"run1_{step:06d}.safetensors", "weights", step, False, size)


FINAL_STATE = RunItem("final", "state", None, True, 1000)
FINAL_WEIGHTS = RunItem("run1_final.safetensors", "weights", None, True, 100)


def _numbered(steps) -> list[RunItem]:
    items: list[RunItem] = []
    for step in steps:
        items += [_state(step), _weights(step)]
    return items


# Fixture A: steps 100..1000 by 100 plus a final: 22 items.
A = _numbered(range(100, 1001, 100)) + [FINAL_STATE, FINAL_WEIGHTS]
# Fixture B: steps 100..500, no final: 10 items.
B = _numbered(range(100, 501, 100))
# Fixture C: steps 250, 500, 750, 1000, no final, with three validation records.
C = _numbered([250, 500, 750, 1000])
C_RECORDS = [(200, 0.50), (400, 0.30), (800, 0.40)]
C_SCORES = {
    250: Score(0.50, 200),
    500: Score(0.30, 400),
    750: Score(0.30, 400),
    1000: Score(0.40, 800),
}
# Scores for fixture A, so the validation preset can run on it: step 400 wins.
A_SCORES = {s: Score(1.0 if s != 400 else 0.1, s) for s in range(100, 1001, 100)}


def _names(items) -> set[str]:
    return {i.name for i in items}


def _step_names(*steps: int) -> set[str]:
    return {f"checkpoint-{s:06d}" for s in steps} | {f"run1_{s:06d}.safetensors" for s in steps}


def _kwargs(preset: str, scores=None) -> dict:
    if preset == "keep_every_nth":
        return {"every_n": 3}
    if preset == "keep_best_validation":
        return {"scores": scores if scores is not None else A_SCORES}
    return {}


def test_keep_last_keeps_only_final_when_there_is_one():
    plan = plan_cleanup(A, "keep_last")
    assert len(plan.delete) == 20
    assert _names(plan.delete) == _step_names(*range(100, 1001, 100))
    assert plan.bytes_freed == 11000
    plan_b = plan_cleanup(B, "keep_last")
    assert {i.name for i, _ in plan_b.keep} == _step_names(500)
    assert len(plan_b.delete) == 8


def test_keep_weights_last_state():
    plan = plan_cleanup(A, "keep_weights_last_state")
    assert _names(plan.delete) == {f"checkpoint-{s:06d}" for s in range(100, 1001, 100)}
    assert plan.bytes_freed == 10000
    kept = {i.name for i, _ in plan.keep}
    assert kept == {f"run1_{s:06d}.safetensors" for s in range(100, 1001, 100)} | {
        "run1_final.safetensors",
        "final",
    }


def test_keep_final_deletes_the_twin_and_is_unavailable_without_a_final():
    plan = plan_cleanup(A, "keep_final")
    assert len(plan.delete) == 20
    assert "checkpoint-001000" in _names(plan.delete)
    assert {i.name for i, _ in plan.keep} == {"final", "run1_final.safetensors"}
    with pytest.raises(PresetUnavailable):
        plan_cleanup(B, "keep_final")
    reason = preset_availability(B, {})["keep_final"]
    assert isinstance(reason, str) and reason
    assert preset_availability(A, {})["keep_final"] is None


def test_keep_every_nth():
    plan = plan_cleanup(A, "keep_every_nth", every_n=3)
    assert _names(plan.delete) == _step_names(100, 200, 400, 500, 700, 800)
    assert len(plan.delete) == 12
    assert plan.bytes_freed == 6600
    assert {"final", "run1_final.safetensors"} <= {i.name for i, _ in plan.keep}
    plan_b = plan_cleanup(B, "keep_every_nth", every_n=2)
    assert _names(plan_b.delete) == _step_names(100, 300)
    assert len(plan_b.delete) == 4
    for bad in (1, 0, None):
        with pytest.raises(ValueError):
            plan_cleanup(A, "keep_every_nth", every_n=bad)


def test_nearest_scores_takes_the_newest_record_at_or_before_the_step():
    assert nearest_scores([250, 500, 750, 1000], C_RECORDS) == C_SCORES
    assert nearest_scores([100], C_RECORDS) == {}


def test_keep_best_validation_breaks_a_tie_toward_the_lower_step():
    plan = plan_cleanup(C, "keep_best_validation", scores=C_SCORES)
    assert {i.name for i, _ in plan.keep} == _step_names(500)
    assert len(plan.delete) == 6
    with pytest.raises(PresetUnavailable):
        plan_cleanup(C, "keep_best_validation", scores={})
    assert isinstance(preset_availability(C, {})["keep_best_validation"], str)
    assert preset_availability(C, C_SCORES)["keep_best_validation"] is None


@pytest.mark.parametrize("preset", [p for p in PRESETS if p != "delete_all"])
def test_every_preset_keeps_protected_folders_except_delete_all(preset):
    protected = {"checkpoint-000100": "resume"}
    plan = plan_cleanup(A, preset, protected=protected, **_kwargs(preset))
    assert "checkpoint-000100" not in _names(plan.delete)
    assert (_state(100), "resume") in plan.keep


def test_the_validation_preset_keeps_a_protected_folder_on_c():
    plan = plan_cleanup(
        C,
        "keep_best_validation",
        scores=C_SCORES,
        protected={"checkpoint-001000": "resume"},
    )
    assert len(plan.delete) == 5
    assert plan.bytes_freed == 2300
    assert _names(plan.delete) == _step_names(250, 750) | {"run1_001000.safetensors"}


def test_delete_all_ignores_protection():
    plan = plan_cleanup(A, "delete_all", protected={"checkpoint-000100": "resume"})
    assert len(plan.delete) == 22
    assert plan.bytes_freed == 12100


@pytest.mark.parametrize("preset", PRESETS)
def test_final_goes_only_under_delete_all(preset):
    plan = plan_cleanup(A, preset, **_kwargs(preset))
    finals = {"final", "run1_final.safetensors"} & _names(plan.delete)
    if preset == "delete_all":
        assert finals == {"final", "run1_final.safetensors"}
    else:
        assert finals == set()


@pytest.mark.parametrize("preset", PRESETS)
def test_a_link_item_is_never_in_a_delete_set(preset):
    link = RunItem("checkpoint-000050", "state", 50, False, 0, link=True)
    plan = plan_cleanup([link, *A], preset, **_kwargs(preset))
    assert link not in plan.delete
    assert (link, "link") in plan.keep


# Fixture D, shaped like a real run: step 300's save failed, older state
# folders were pruned by the trainer, and the final save left its twin
# checkpoint-000500 (which has no step weights: the final save writes only
# run1_final.safetensors).
D = [
    _weights(100), _weights(200), _weights(400), FINAL_WEIGHTS,
    _state(400), _state(500), FINAL_STATE,
]
D_SCORES = nearest_scores([100, 200, 400, 500], [(150, 0.40), (350, 0.20)])
D_EXPECTED = {
    "keep_last": ({"run1_000100.safetensors", "run1_000200.safetensors", "run1_000400.safetensors",
                   "checkpoint-000400", "checkpoint-000500"}, 2300),
    "keep_final": ({"run1_000100.safetensors", "run1_000200.safetensors", "run1_000400.safetensors",
                    "checkpoint-000400", "checkpoint-000500"}, 2300),
    "keep_weights_last_state": ({"checkpoint-000400", "checkpoint-000500"}, 2000),
    "keep_every_nth": ({"run1_000100.safetensors", "run1_000400.safetensors", "checkpoint-000400"}, 1200),
    "keep_best_validation": ({"run1_000100.safetensors", "run1_000200.safetensors",
                              "checkpoint-000500"}, 1200),
}


@pytest.mark.parametrize("preset", PRESETS)
def test_presets_on_a_real_shaped_run(preset):
    assert sum(i.bytes for i in D) == 3400
    kwargs = {"every_n": 2} if preset == "keep_every_nth" else {}
    plan = plan_cleanup(D, preset, protected={"final": "resume"}, scores=D_SCORES, **kwargs)
    if preset == "delete_all":
        assert (len(plan.delete), plan.bytes_freed) == (7, 3400)
        return
    names, freed = D_EXPECTED[preset]
    assert (_names(plan.delete), plan.bytes_freed) == (names, freed)


def _expert(stem: str, expert: str, size: int = 100) -> RunItem:
    step = None if stem == "final" else int(stem)
    return RunItem(f"run1_{stem}_{expert}_noise.safetensors", "weights", step, stem == "final", size)


# Fixture W: a dual-expert run; step 200 saved only its high-noise expert. 8 items, 3500 bytes.
W = [
    _state(100), _state(200), FINAL_STATE,
    _expert("000100", "high"), _expert("000100", "low"), _expert("000200", "high"),
    _expert("final", "high"), _expert("final", "low"),
]
W_PAIR_100 = {"run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"}
W_STATES = {"checkpoint-000100", "checkpoint-000200"}


def _left(item: RunItem) -> RunItem:
    """The item under the name an interrupted removal left it."""
    return replace(item, name=f".{item.name}.removing-0123456789ab")


PAIR_FINAL = [_expert("final", "high"), _expert("final", "low")]


def _weights_pair(step: int) -> list[RunItem]:
    return [_expert(f"{step:06d}", "high"), _expert(f"{step:06d}", "low")]


@pytest.mark.parametrize("left", [
    pytest.param(_left(PAIR_FINAL[1]), id="weights"),
    pytest.param(_left(FINAL_STATE), id="state"),
    pytest.param(replace(_left(PAIR_FINAL[1]), link=True), id="link"),
])
@pytest.mark.parametrize("beside", [[], PAIR_FINAL], ids=["alone", "saved-again"])
def test_storage_plan_leftover_makes_every_keeping_preset_unavailable(left, beside):
    """By its name alone, whatever lies beside it: no preset guesses what its step still holds."""
    items = [_expert("000100", "high"), _expert("000100", "low"), *beside, left]
    scores = {100: Score(0.2, 100)}
    reasons = preset_availability(items, scores)
    assert reasons.pop("delete_all") is None
    assert set(reasons) == {p for p in PRESETS if p != "delete_all"}
    for preset, reason in reasons.items():
        assert left.name in reason and "cut short" in reason
        with pytest.raises(PresetUnavailable, match="cut short"):
            plan_cleanup(items, preset, every_n=2, scores=scores)
    assert W_PAIR_100 <= _names(plan_cleanup(items, "delete_all").delete)
    assert _names(plan_cleanup(items, SELECTED, names=W_PAIR_100).delete) == W_PAIR_100


@pytest.mark.parametrize("half", PAIR_FINAL, ids=["high", "low"])
@pytest.mark.parametrize("state", [[], [FINAL_STATE]], ids=["no-state", "state"])
def test_storage_restored_lone_final_expert_preserves_last_complete_pair(half, state):
    """Half of a final pair, in a run whose other save is a pair, decides nothing and stays."""
    items = [_weights_pair(100), _weights_pair(200), [half], state]
    items = [i for part in items for i in part]
    plan = plan_cleanup(items, "keep_last")
    assert _names(plan.delete) == W_PAIR_100
    assert preset_availability(items, {})["keep_final"]
    with pytest.raises(PresetUnavailable):
        plan_cleanup(items, "keep_final")
    for preset in ("keep_weights_last_state", "keep_every_nth", "keep_best_validation"):
        plan = plan_cleanup(items, preset, every_n=2, scores={100: Score(0.2, 100)})
        assert half.name not in _names(plan.delete), preset
    assert half.name in _names(plan_cleanup(items, "delete_all").delete)
    assert _names(plan_cleanup(items, SELECTED, names={half.name}).delete) == {half.name}


def test_storage_plan_numbered_half_pair_is_never_the_newest_or_best():
    items = [*_weights_pair(100), _state(200), _expert("000200", "high")]
    assert not W_PAIR_100 & _names(plan_cleanup(items, "keep_last").delete)
    assert not W_PAIR_100 & _names(plan_cleanup(items, "keep_every_nth", every_n=2).delete)
    best = plan_cleanup(items, "keep_best_validation", scores={100: Score(0.5, 100), 200: Score(0.1, 200)})
    assert not W_PAIR_100 & _names(best.delete)


def test_storage_plan_run_of_one_expert_has_no_half_pairs():
    items = [_expert("000100", "high"), _expert("000200", "high"), _expert("final", "high")]
    numbered = {"run1_000100_high_noise.safetensors", "run1_000200_high_noise.safetensors"}
    assert _names(plan_cleanup(items, "keep_last").delete) == numbered
    assert _names(plan_cleanup(items, "keep_final").delete) == numbered
    assert _names(plan_cleanup(items[:2], "keep_last").delete) == {"run1_000100_high_noise.safetensors"}


def test_storage_plan_single_final_counts_beside_another_names_pairs():
    single = RunItem("other_final.safetensors", "weights", None, True, 100)
    items = [*_weights_pair(100), RunItem("other_000100.safetensors", "weights", 100, False, 100), single]
    for preset in ("keep_last", "keep_final"):
        assert single.name not in _names(plan_cleanup(items, preset).delete)
        assert W_PAIR_100 <= _names(plan_cleanup(items, preset).delete)
    # Beside the other name's half final too: the single one is a complete final.
    assert single.name not in _names(plan_cleanup([*items, PAIR_FINAL[0]], "keep_final").delete)


def test_storage_plan_leftover_reason_advises_a_rename_only_for_a_whole_save():
    left = _left(PAIR_FINAL[1])
    assert preset_availability([left], {})["keep_last"] == (
        f"an earlier delete was cut short: {left.name}; delete it, "
        "or rename it back only if every file of that save is still there")


@pytest.mark.parametrize("preset,every_n,names,freed", [
    ("keep_last", None, W_STATES | W_PAIR_100 | {"run1_000200_high_noise.safetensors"}, 2300),
    ("keep_final", None, W_STATES | W_PAIR_100 | {"run1_000200_high_noise.safetensors"}, 2300),
    ("keep_weights_last_state", None, W_STATES, 2000),
    ("keep_every_nth", 2, {"checkpoint-000200", "run1_000200_high_noise.safetensors"}, 1100),  # 200 is half a pair
])
def test_expert_files_of_a_step_go_together(preset, every_n, names, freed):
    assert (len(W), sum(i.bytes for i in W)) == (8, 3500)
    plan = plan_cleanup(W, preset, every_n=every_n, protected={"final": "resume"})
    assert (_names(plan.delete), plan.bytes_freed) == (names, freed)
    plan = plan_cleanup(W, "delete_all", protected={"final": "resume"})
    assert (len(plan.delete), plan.bytes_freed) == (8, 3500)


def _replaced(items, name: str, **changes) -> list[RunItem]:
    return [RunItem(**{**i.__dict__, **changes}) if i.name == name else i for i in items]


def test_a_link_or_problem_in_a_step_keeps_its_group():
    linked = _replaced(W, "run1_000100_low_noise.safetensors", link=True)
    plan = plan_cleanup(linked, "keep_last")
    kept = {i.name: why for i, why in plan.keep}
    assert {n: kept.get(n) for n in W_PAIR_100} == {n: "link" for n in W_PAIR_100}
    assert not W_PAIR_100 & _names(plan.delete)
    broken = _replaced(W, "checkpoint-000100", problem="unreadable: x")
    for preset in PRESETS:
        if preset == "keep_best_validation":
            continue
        plan = plan_cleanup(broken, preset, every_n=2)
        kept = {i.name: why for i, why in plan.keep}
        assert kept.get("checkpoint-000100") == "unreadable: x", preset


UNAVAILABLE = {("keep_final", "B"), ("keep_final", "C"),
               ("keep_best_validation", "A"), ("keep_best_validation", "B"),
               ("keep_best_validation", "W")}


def _cases():
    for preset in PRESETS:
        for name, items, scores in (("A", A, {}), ("B", B, {}), ("C", C, C_SCORES), ("D", D, D_SCORES),
                                    ("W", W, {})):
            yield pytest.param(preset, name, items, scores, id=f"{preset}-{name}")


@pytest.mark.parametrize("preset,fixture,items,scores", list(_cases()))
def test_delete_and_keep_partition_the_items(preset, fixture, items, scores):
    kwargs = {"every_n": 3} if preset == "keep_every_nth" else {}
    if (preset, fixture) in UNAVAILABLE:
        with pytest.raises(PresetUnavailable):
            plan_cleanup(items, preset, scores=scores, **kwargs)
        assert preset_availability(items, scores)[preset]
        return
    plan = plan_cleanup(items, preset, scores=scores, **kwargs)
    assert isinstance(plan, CleanupPlan)
    deleted = list(plan.delete)
    kept = [i for i, _ in plan.keep]
    assert not set(deleted) & set(kept)
    assert sorted(deleted + kept, key=lambda i: i.name) == sorted(items, key=lambda i: i.name)
    assert plan.bytes_freed == sum(i.bytes for i in deleted)


def test_an_unknown_preset_is_refused():
    with pytest.raises(ValueError):
        plan_cleanup(A, "keep_everything")


def test_storage_plan_selection_deletes_exactly_the_named_items():
    names = {"checkpoint-000100", "run1_000300.safetensors"}
    plan = plan_cleanup(B, "delete_selected", names=names)
    assert _names(plan.delete) == names
    assert plan.bytes_freed == 1100
    assert [why for _, why in plan.keep] == ["preset"] * 8


def test_storage_plan_selection_keeps_a_held_item():
    linked = _replaced(B, "checkpoint-000200", link=True)
    plan = plan_cleanup(linked, "delete_selected", names={"checkpoint-000200", "checkpoint-000300"})
    assert _names(plan.delete) == {"checkpoint-000300"}
    assert {i.name: why for i, why in plan.keep}["checkpoint-000200"] == "link"
    broken = _replaced(B, "run1_000200.safetensors", problem="unreadable: x")
    plan = plan_cleanup(broken, "delete_selected", names={"run1_000200.safetensors"})
    assert plan.delete == ()
    assert {i.name: why for i, why in plan.keep}["run1_000200.safetensors"] == "unreadable: x"


def test_storage_plan_selection_keeps_the_weights_of_a_held_step():
    linked = _replaced(W, "run1_000100_low_noise.safetensors", link=True)
    plan = plan_cleanup(linked, "delete_selected", names={"run1_000100_high_noise.safetensors"})
    assert plan.delete == ()
    assert {i.name: why for i, why in plan.keep}["run1_000100_high_noise.safetensors"] == "link"


def test_storage_plan_selection_keeps_part_of_a_pair():
    high, low = "run1_000100_high_noise.safetensors", "run1_000100_low_noise.safetensors"
    plan = plan_cleanup(W, "delete_selected", names={high, "checkpoint-000100"})
    assert _names(plan.delete) == {"checkpoint-000100"}
    why = {i.name: reason for i, reason in plan.keep}
    assert (why[high], why[low]) == ("its pair is not selected", "preset")
    plan = plan_cleanup(W, "delete_selected", names={high, low})
    assert (_names(plan.delete), plan.bytes_freed) == (W_PAIR_100, 200)


def test_storage_plan_selection_ignores_protection_like_delete_all():
    # An older state keep_last deletes unless it is protected.
    protected = {"checkpoint-000100": "resume"}
    plan = plan_cleanup(B, "delete_selected", names={"checkpoint-000100"}, protected=protected)
    assert (_names(plan.delete), plan.bytes_freed) == ({"checkpoint-000100"}, 1000)
    assert "checkpoint-000100" in _names(plan_cleanup(B, "keep_last").delete)
    control = plan_cleanup(B, "keep_last", protected=protected)
    assert "checkpoint-000100" not in _names(control.delete)


def test_storage_plan_selection_needs_names():
    with pytest.raises(ValueError, match="names"):
        plan_cleanup(B, "delete_selected")
    assert "delete_selected" not in PRESETS
    assert len(PRESETS) == 6
