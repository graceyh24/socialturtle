import json
from types import SimpleNamespace

import numpy as np
import pytest

from final_project.vlm_target_selector import (
    HARVARD_OPENAI_BASE_URL,
    OpenAITargetSelector,
    VLMAction,
    VLMActionDecision,
    parse_action_decision,
    serialize_action_decision,
)


def _response(
    action, person_id=None, question=None, confidence=0.0,
    inspection_distance_m=None, matching_ids=None,
):
    if matching_ids is None:
        matching_ids = [person_id] if action == "APPROACH" else []
    return json.dumps(
        {
            "action": action,
            "args": {
                "id": person_id,
                "question": question,
                "inspection_distance_m": inspection_distance_m,
            },
            "match_confidence": confidence,
            "matching_ids": matching_ids,
            "reason": "Visible clothing resembles the description.",
        }
    )


def test_approach_accepts_confidence_above_threshold():
    decision = parse_action_decision(
        _response("APPROACH", person_id=7, confidence=0.81),
        candidate_ids=[4, 7],
        confidence_threshold=0.8,
    )

    assert decision.action is VLMAction.APPROACH
    assert decision.person_id == 7
    assert decision.match_confidence == 0.81


def test_inspect_accepts_best_candidate_below_threshold():
    decision = parse_action_decision(
        _response("INSPECT", person_id=7, confidence=0.79, inspection_distance_m=1.8),
        candidate_ids=[7],
        confidence_threshold=0.8,
    )

    assert decision.action is VLMAction.INSPECT
    assert decision.person_id == 7
    assert decision.inspection_distance_m == 1.8


def test_high_confidence_overrides_inspect_and_discards_inspection_arguments():
    decision = parse_action_decision(
        _response(
            "INSPECT", person_id=7, confidence=0.9, question="What is on their shirt?",
            inspection_distance_m=1.8, matching_ids=[4, 7],
        ),
        candidate_ids=[4, 7],
        confidence_threshold=0.8,
    )
    assert decision.action is VLMAction.APPROACH
    assert decision.person_id == 7
    assert decision.clarification_question is None
    assert decision.inspection_distance_m is None
    assert decision.matching_ids == (7,)


def test_unknown_candidate_id_is_rejected():
    with pytest.raises(ValueError, match="visible box IDs"):
        parse_action_decision(
            _response("APPROACH", person_id=9, confidence=0.99),
            candidate_ids=[7],
            confidence_threshold=0.8,
        )


def test_approach_threshold_is_inclusive():
    decision = parse_action_decision(
        _response("APPROACH", person_id=7, confidence=0.8), [7], 0.8
    )
    assert decision.action is VLMAction.APPROACH
    with pytest.raises(ValueError, match="APPROACH requires exactly one match"):
        parse_action_decision(
            _response("APPROACH", person_id=7, confidence=0.79), [7], 0.8
        )


def test_actions_requiring_missing_context_are_disabled():
    with pytest.raises(ValueError, match="not enabled"):
        parse_action_decision(
            _response("EXPLORE_ROOM"),
            candidate_ids=[7],
            confidence_threshold=0.8,
        )


def test_multiple_matches_carry_a_clarification_question():
    decision = parse_action_decision(
        _response(
            "ASK_CLARIFICATION",
            question="Which person should I follow?",
            matching_ids=[4, 7],
        ),
        candidate_ids=[4, 7],
        confidence_threshold=0.8,
        allowed_actions=(VLMAction.ASK_CLARIFICATION,),
    )

    assert decision.clarification_question == "Which person should I follow?"
    assert decision.matching_ids == (4, 7)


def test_explore_action_has_no_arguments():
    decision = parse_action_decision(
        _response("EXPLORE_ROOM"),
        candidate_ids=[7],
        confidence_threshold=0.8,
        allowed_actions=(VLMAction.EXPLORE_ROOM,),
    )

    assert decision.action is VLMAction.EXPLORE_ROOM


def test_stop_requires_null_arguments():
    decision = parse_action_decision(
        _response("STOP"),
        candidate_ids=[7],
        confidence_threshold=0.8,
    )

    assert decision.action is VLMAction.STOP
    assert decision.person_id is None


def test_action_serialization_preserves_arguments_for_ros_consumer():
    decision = VLMActionDecision(
        action=VLMAction.INSPECT,
        person_id=7,
        clarification_question=None,
        match_confidence=0.6,
        reason="The clothing match is uncertain.",
        inspection_distance_m=2.5,
    )

    assert json.loads(serialize_action_decision(decision)) == {
        "action": "INSPECT",
        "args": {"id": 7, "question": None, "inspection_distance_m": 2.5},
        "match_confidence": 0.6,
        "matching_ids": [],
        "reason": "The clothing match is uncertain.",
    }


def test_selector_sends_annotated_image_and_parses_action():
    request = {}

    class FakeResponses:
        def create(self, **kwargs):
            request.update(kwargs)
            return SimpleNamespace(
                output_text=_response("APPROACH", person_id=7, confidence=0.95)
            )

    selector = OpenAITargetSelector.__new__(OpenAITargetSelector)
    selector.model = "gpt-4o-mini"
    selector.client = SimpleNamespace(responses=FakeResponses())

    decision = selector.select_action(
        np.zeros((32, 32, 3), dtype=np.uint8),
        "I am in the green shirt",
        [9, 7],
        0.8,
        candidate_distances_m={7: 2.1},
    )

    assert decision.person_id == 7
    assert request["store"] is False
    content = request["input"][0]["content"]
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert "Visible box IDs: [9, 7]" in content[0]["text"]
    assert "Score how well each visible candidate matches" in content[0]["text"]
    assert "{7: 2.1}" in content[0]["text"]
    schema = request["text"]["format"]["schema"]
    assert schema["properties"]["args"]["required"] == ["id", "question", "inspection_distance_m"]
    assert schema["properties"]["action"]["enum"] == [
        "APPROACH",
        "INSPECT",
        "ASK_CLARIFICATION",
        "STOP",
    ]


def test_selector_uses_harvard_v2_api_key_header(monkeypatch):
    import openai

    client_options = {}

    class FakeOpenAI:
        def __init__(self, **kwargs):
            client_options.update(kwargs)

    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    OpenAITargetSelector("test-key", "gpt-4o-mini")

    assert client_options["base_url"] == HARVARD_OPENAI_BASE_URL
    assert client_options["default_headers"] == {"api-key": "test-key"}


def test_explore_uses_coverage_counts_and_rejects_coordinates():
    coverage = {"searched_percent": 60.0, "unsearched_cells": 150}
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    selector = OpenAITargetSelector.__new__(OpenAITargetSelector)
    selector.model = "gpt-4o-mini"

    result = json.loads(_response("EXPLORE_ROOM"))

    def respond(**request):
        prompt = request["input"][0]["content"][0]["text"]
        assert "60.0% searched, 150 unsearched floor cells" in prompt
        actions = request["text"]["format"]["schema"]["properties"]["action"]["enum"]
        assert "EXPLORE_ROOM" in actions
        assert "STOP" not in actions
        assert "ASK_CLARIFICATION" not in actions
        return SimpleNamespace(output_text=json.dumps(result))

    selector.client = SimpleNamespace(responses=SimpleNamespace(create=respond))
    assert selector.select_action(frame, "Green shirt", [], 0.8, coverage).action is (
        VLMAction.EXPLORE_ROOM
    )
    assert selector.select_action(frame, "Green shirt", [2], 0.8, coverage).action is (
        VLMAction.EXPLORE_ROOM
    )
    result["args"]["x"] = 3
    with pytest.raises(ValueError, match="invalid shape"):
        selector.select_action(frame, "Green shirt", [2], 0.8, coverage)


@pytest.mark.parametrize("candidate_ids", [[], [2]])
def test_exhausted_search_allows_stop(candidate_ids):
    selector = OpenAITargetSelector.__new__(OpenAITargetSelector)
    selector.model = "gpt-4o-mini"

    def respond(**request):
        content = request["input"][0]["content"]
        assert len(content) == (2 if candidate_ids else 1)
        actions = request["text"]["format"]["schema"]["properties"]["action"]["enum"]
        assert actions == (["APPROACH", "INSPECT", "STOP"] if candidate_ids else ["STOP"])
        return SimpleNamespace(output_text=_response("STOP"))

    selector.client = SimpleNamespace(responses=SimpleNamespace(create=respond))
    decision = selector.select_action(
        np.zeros((32, 32, 3), dtype=np.uint8),
        "Follow the person in a green shirt.",
        candidate_ids,
        0.8,
        coverage={"searched_percent": 100.0, "unsearched_cells": 0},
    )
    assert decision.action is VLMAction.STOP


@pytest.mark.parametrize("distance", [None, True, 0.2, 5.5, float("nan")])
def test_inspect_rejects_invalid_standoff(distance):
    with pytest.raises(ValueError, match="bounded inspection distance"):
        parse_action_decision(
            _response("INSPECT", person_id=7, inspection_distance_m=distance), [7], 0.8
        )


def test_clipped_person_gets_a_retreat_only_inspection():
    selector = OpenAITargetSelector.__new__(OpenAITargetSelector)
    selector.model = "fake"
    selector.client = SimpleNamespace(responses=SimpleNamespace(create=lambda **_: SimpleNamespace(
        output_text=_response("INSPECT", person_id=7, inspection_distance_m=1.8),
    )))
    decision = selector.select_action(
        np.zeros((30, 30, 3), dtype=np.uint8), "green shirt", [7], 0.8,
        candidate_distances_m={7: 2.1}, cropped_ids=(7,),
    )
    assert decision.inspection_distance_m == pytest.approx(2.5)
    assert decision.retreat_for_framing
    assert json.loads(serialize_action_decision(decision))["args"]["retreat_for_framing"]


def test_approach_locks_the_selected_confident_match():
    decision = parse_action_decision(
        _response("APPROACH", person_id=7, confidence=0.9, matching_ids=[4, 7]),
        [4, 7], 0.8,
    )
    assert decision.person_id == 7
    assert decision.matching_ids == (7,)


def test_clarification_rejects_a_single_match():
    with pytest.raises(ValueError, match="multiple confident matches"):
        parse_action_decision(
            _response("ASK_CLARIFICATION", question="Who?", matching_ids=[7]),
            [4, 7], 0.8, allowed_actions=(VLMAction.ASK_CLARIFICATION,),
        )
