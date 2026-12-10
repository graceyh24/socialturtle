import base64
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Sequence

import cv2
import numpy as np

HARVARD_OPENAI_BASE_URL = (
    "https://go.apis.huit.harvard.edu/ais-openai-direct/v2/"
)


class VLMAction(str, Enum):
    APPROACH = "APPROACH"
    INSPECT = "INSPECT"
    TURN = "TURN"
    EXPLORE_ROOM = "EXPLORE_ROOM"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    STOP = "STOP"


VISUAL_ACTIONS = (
    VLMAction.APPROACH,
    VLMAction.INSPECT,
    VLMAction.STOP,
)


@dataclass(frozen=True)
class VLMActionDecision:
    action: VLMAction
    person_id: Optional[int]
    turn_degrees: Optional[int]
    clarification_question: Optional[str]
    match_confidence: float
    reason: str


def serialize_action_decision(decision: VLMActionDecision) -> str:
    return json.dumps(
        {
            "action": decision.action.value,
            "args": {
                "id": decision.person_id,
                "degrees": decision.turn_degrees,
                "question": decision.clarification_question,
            },
            "match_confidence": decision.match_confidence,
            "reason": decision.reason,
        },
        separators=(",", ":"),
    )


def parse_action_decision(
    response_text: str,
    candidate_ids: Sequence[int],
    confidence_threshold: float,
    allowed_actions: Sequence[VLMAction] = VISUAL_ACTIONS,
) -> VLMActionDecision:
    try:
        result = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError("VLM response was not valid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("VLM response must be a JSON object")
    if set(result) != {"action", "args", "match_confidence", "reason"}:
        raise ValueError("VLM response has an invalid shape")

    try:
        action = VLMAction(result["action"])
    except (TypeError, ValueError) as exc:
        raise ValueError("VLM returned an unknown action") from exc
    if action not in allowed_actions:
        raise ValueError(f"VLM action {action.value} is not enabled")

    args = result["args"]
    if not isinstance(args, dict) or set(args) != {"id", "degrees", "question"}:
        raise ValueError("VLM action args have an invalid shape")

    confidence = result["match_confidence"]
    if type(confidence) not in (int, float) or not math.isfinite(confidence):
        raise ValueError("VLM match_confidence must be a finite number")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("VLM match_confidence must be between 0 and 1")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0 and 1")

    reason = result["reason"]
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("VLM reason must be a non-empty string")

    person_id = args["id"]
    turn_degrees = args["degrees"]
    question = args["question"]

    if action in (VLMAction.APPROACH, VLMAction.INSPECT):
        if type(person_id) is not int:
            raise ValueError(f"{action.value} requires an integer id")
        if person_id not in candidate_ids:
            raise ValueError(f"VLM selected unknown box ID {person_id}")
        if turn_degrees is not None or question is not None:
            raise ValueError(f"{action.value} does not accept other arguments")
        if action is VLMAction.APPROACH and confidence <= confidence_threshold:
            raise ValueError("APPROACH requires confidence above the threshold")
        if action is VLMAction.INSPECT and confidence > confidence_threshold:
            raise ValueError("INSPECT requires confidence at or below the threshold")
    elif action is VLMAction.TURN:
        if person_id is not None or question is not None:
            raise ValueError("TURN accepts only the degrees argument")
        if type(turn_degrees) is not int or not -180 <= turn_degrees <= 180:
            raise ValueError("TURN degrees must be an integer from -180 to 180")
        if turn_degrees == 0:
            raise ValueError("TURN degrees must not be zero")
    elif action is VLMAction.ASK_CLARIFICATION:
        if person_id is not None or turn_degrees is not None:
            raise ValueError("ASK_CLARIFICATION accepts only the question argument")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("ASK_CLARIFICATION requires a non-empty question")
    else:
        if person_id is not None or turn_degrees is not None or question is not None:
            raise ValueError(f"{action.value} does not accept arguments")

    return VLMActionDecision(
        action=action,
        person_id=person_id,
        turn_degrees=turn_degrees,
        clarification_question=question,
        match_confidence=float(confidence),
        reason=reason.strip(),
    )


class OpenAITargetSelector:
    def __init__(self, api_key: str, model: str, timeout_sec: float = 15.0):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=api_key,
            base_url=HARVARD_OPENAI_BASE_URL,
            default_headers={"api-key": api_key},
            timeout=timeout_sec,
            max_retries=0,
        )
        self.model = model

    def select_action(
        self,
        annotated_frame: np.ndarray,
        target_description: str,
        candidate_ids: Sequence[int],
        confidence_threshold: float,
    ) -> VLMActionDecision:
        if not candidate_ids:
            return VLMActionDecision(
                action=VLMAction.STOP,
                person_id=None,
                turn_degrees=None,
                clarification_question=None,
                match_confidence=0.0,
                reason="No person candidates are visible.",
            )

        try:
            success, encoded = cv2.imencode(
                ".jpg",
                annotated_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 75],
            )
        except cv2.error as exc:
            raise RuntimeError(
                "Could not encode annotated frame for VLM"
            ) from exc
        if not success:
            raise RuntimeError(
                "Could not encode annotated frame for VLM"
            )

        image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        image_url = "data:image/jpeg;base64," + image_data
        candidates = sorted(set(candidate_ids))
        prompt = (
            "Choose one action using only the supplied annotated image and "
            "the visible candidate IDs. The target description is "
            f"{target_description!r}. Available candidate IDs: {candidates}. "
            f"The confidence threshold is {confidence_threshold:.2f}. "
            "Use APPROACH with args.id only when the visible evidence strongly "
            "matches the description and match_confidence is strictly above "
            "the threshold. Use INSPECT with args.id for the most plausible "
            "visible candidate when evidence is insufficient or confidence is "
            "at or below the threshold. Use STOP when no candidate is a "
            "plausible match. Do not invent identity, clothing, or other "
            "details that are not visible. "
            "This request has no audio transcript or confidence, no previous "
            "view/search history, and no SLAM map or unexplored-region data. "
            "Therefore do not choose ASK_CLARIFICATION, EXPLORE_ROOM, or TURN. "
            "For APPROACH and INSPECT set args.id to an ID from the candidate "
            "list; set the other args to null. For STOP set all args to null. "
            "Return a concise reason based only on the visible evidence."
        )
        response = self.client.responses.create(
            model=self.model,
            store=False,
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": prompt},
                        {
                            "type": "input_image",
                            "image_url": image_url,
                            "detail": "high",
                        },
                    ],
                }
            ],
            text={
                "format": {
                    "type": "json_schema",
                    "name": "robot_action_decision",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": [action.value for action in VISUAL_ACTIONS],
                            },
                            "args": {
                                "type": "object",
                                "properties": {
                                    "id": {
                                        "anyOf": [
                                            {"type": "integer"},
                                            {"type": "null"},
                                        ]
                                    },
                                    "degrees": {
                                        "anyOf": [
                                            {"type": "integer"},
                                            {"type": "null"},
                                        ]
                                    },
                                    "question": {
                                        "anyOf": [
                                            {"type": "string"},
                                            {"type": "null"},
                                        ]
                                    },
                                },
                                "required": ["id", "degrees", "question"],
                                "additionalProperties": False,
                            },
                            "match_confidence": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "reason": {"type": "string"},
                        },
                        "required": [
                            "action",
                            "args",
                            "match_confidence",
                            "reason",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
        )
        if not response.output_text:
            raise ValueError("VLM returned no structured action decision")

        return parse_action_decision(
            response.output_text,
            candidate_ids,
            confidence_threshold,
        )
