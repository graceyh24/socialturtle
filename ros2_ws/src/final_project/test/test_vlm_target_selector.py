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


def _response(action, person_id=None, degrees=None, question=None, confidence=0.0):
    return json.dumps(
        {
            "action": action,
            "args": {
                "id": person_id,
                "degrees": degrees,
                "question": question,
            },
            "match_confidence": confidence,
            "reason": "Visible clothing resembles the description.",
        }
    )


def test_approach_requires_confidence_above_threshold():
    decision = parse_action_decision(
        _response("APPROACH", person_id=7, confidence=0.81),
        candidate_ids=[4, 7],
        confidence_threshold=0.8,
    )

    assert decision.action is VLMAction.APPROACH
    assert decision.person_id == 7
    assert decision.match_confidence == 0.81


def test_inspect_accepts_best_candidate_at_or_below_threshold():
    decision = parse_action_decision(
        _response("INSPECT", person_id=7, confidence=0.8),
        candidate_ids=[7],
        confidence_threshold=0.8,
    )

    assert decision.action is VLMAction.INSPECT
    assert decision.person_id == 7


def test_unknown_candidate_id_is_rejected():
    with pytest.raises(ValueError, match="unknown box ID"):
        parse_action_decision(
            _response("APPROACH", person_id=9, confidence=0.99),
            candidate_ids=[7],
            confidence_threshold=0.8,
        )


def test_approach_at_threshold_is_rejected():
    with pytest.raises(ValueError, match="APPROACH requires confidence"):
        parse_action_decision(
            _response("APPROACH", person_id=7, confidence=0.8),
            candidate_ids=[7],
            confidence_threshold=0.8,
        )


def test_actions_requiring_missing_context_are_disabled():
    with pytest.raises(ValueError, match="not enabled"):
        parse_action_decision(
            _response("TURN", degrees=45),
            candidate_ids=[7],
            confidence_threshold=0.8,
        )


def test_future_turn_action_requires_nonzero_bounded_degrees():
    decision = parse_action_decision(
        _response("TURN", degrees=-45),
        candidate_ids=[7],
        confidence_threshold=0.8,
        allowed_actions=(VLMAction.TURN,),
    )

    assert decision.action is VLMAction.TURN
    assert decision.turn_degrees == -45

    with pytest.raises(ValueError, match="must not be zero"):
        parse_action_decision(
            _response("TURN", degrees=0),
            candidate_ids=[7],
            confidence_threshold=0.8,
            allowed_actions=(VLMAction.TURN,),
        )


def test_future_clarification_action_carries_a_question():
    decision = parse_action_decision(
        _response(
            "ASK_CLARIFICATION",
            question="Which person should I follow?",
        ),
        candidate_ids=[7],
        confidence_threshold=0.8,
        allowed_actions=(VLMAction.ASK_CLARIFICATION,),
    )

    assert decision.clarification_question == "Which person should I follow?"


def test_future_explore_action_has_no_arguments():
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
        turn_degrees=None,
        clarification_question=None,
        match_confidence=0.6,
        reason="The clothing match is uncertain.",
    )

    assert json.loads(serialize_action_decision(decision)) == {
        "action": "INSPECT",
        "args": {"id": 7, "degrees": None, "question": None},
        "match_confidence": 0.6,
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
        [7, 9],
        0.8,
    )

    assert decision.person_id == 7
    assert request["store"] is False
    content = request["input"][0]["content"]
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert "no audio transcript" in content[0]["text"]
    schema = request["text"]["format"]["schema"]
    assert schema["properties"]["action"]["enum"] == [
        "APPROACH",
        "INSPECT",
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
