import base64
import json
import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional, Sequence

import cv2
import numpy as np

from .inspection import (
    MIN_INSPECTION_DISTANCE_M, MAX_INSPECTION_DISTANCE_M, framing_standoff,
    valid_inspection_distance,
)

HARVARD_OPENAI_BASE_URL = (
    "https://go.apis.huit.harvard.edu/ais-openai-direct/v2/"
)


class VLMAction(str, Enum):
    APPROACH = "APPROACH"
    INSPECT = "INSPECT"
    EXPLORE_ROOM = "EXPLORE_ROOM"
    ASK_CLARIFICATION = "ASK_CLARIFICATION"
    STOP = "STOP"


VISUAL_ACTIONS = (
    VLMAction.APPROACH,
    VLMAction.INSPECT,
    VLMAction.ASK_CLARIFICATION,
    VLMAction.STOP,
)


@dataclass(frozen=True)
class VLMActionDecision:
    action: VLMAction
    person_id: Optional[int]
    clarification_question: Optional[str]
    match_confidence: float
    reason: str
    inspection_distance_m: Optional[float] = None
    matching_ids: tuple[int, ...] = ()
    retreat_for_framing: bool = False


def serialize_action_decision(decision: VLMActionDecision, motion_id: Optional[int] = None) -> str:
    return json.dumps(
        {
            "action": decision.action.value,
            "args": {
                "id": decision.person_id,
                "question": decision.clarification_question,
                "inspection_distance_m": decision.inspection_distance_m,
                **({"retreat_for_framing": True} if decision.retreat_for_framing else {}),
            },
            "match_confidence": decision.match_confidence,
            "matching_ids": list(decision.matching_ids),
            "reason": decision.reason,
            **({"motion_id": motion_id} if motion_id is not None else {}),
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
    if set(result) != {"action", "args", "match_confidence", "matching_ids", "reason"}:
        raise ValueError("VLM response has an invalid shape")

    try:
        action = VLMAction(result["action"])
    except (TypeError, ValueError) as exc:
        raise ValueError("VLM returned an unknown action") from exc
    args = result["args"]
    if not isinstance(args, dict) or set(args) != {"id", "question", "inspection_distance_m"}:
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

    matching_ids = result["matching_ids"]
    if (not isinstance(matching_ids, list)
            or any(type(person_id) is not int or person_id not in candidate_ids
                   for person_id in matching_ids)
            or len(set(matching_ids)) != len(matching_ids)):
        raise ValueError("matching_ids must contain distinct visible box IDs")

    person_id = args["id"]
    question = args["question"]
    distance = args["inspection_distance_m"]

    selected_id = person_id
    if selected_id is None and len(matching_ids) == 1:
        selected_id = matching_ids[0]
    if (VLMAction.APPROACH in allowed_actions and confidence >= confidence_threshold
            and type(selected_id) is int and selected_id in candidate_ids):
        return VLMActionDecision(
            action=VLMAction.APPROACH,
            person_id=selected_id,
            clarification_question=None,
            match_confidence=float(confidence),
            reason=reason.strip(),
            matching_ids=(selected_id,),
        )
    if action not in allowed_actions:
        raise ValueError(f"VLM action {action.value} is not enabled")

    if action in (VLMAction.APPROACH, VLMAction.INSPECT):
        if type(person_id) is not int:
            raise ValueError(f"{action.value} requires an integer id")
        if person_id not in candidate_ids:
            raise ValueError(f"VLM selected unknown box ID {person_id}")
        if action is VLMAction.APPROACH:
            if question is not None:
                raise ValueError("APPROACH does not accept a question")
            if distance is not None:
                raise ValueError("APPROACH does not accept an inspection distance")
            if confidence < confidence_threshold or matching_ids != [person_id]:
                raise ValueError("APPROACH requires exactly one match at or above the threshold")
        else:
            if not valid_inspection_distance(distance):
                raise ValueError("INSPECT requires a bounded inspection distance in meters")
            # The requested inspection means the candidate still needs visual evidence.
            question = None
            matching_ids = [match_id for match_id in matching_ids if match_id != person_id]
    elif action is VLMAction.ASK_CLARIFICATION:
        if person_id is not None or distance is not None:
            raise ValueError("ASK_CLARIFICATION accepts only the question argument")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("ASK_CLARIFICATION requires a non-empty question")
        if len(matching_ids) < 2:
            raise ValueError("ASK_CLARIFICATION requires multiple confident matches")
    elif person_id is not None or question is not None or distance is not None or matching_ids:
        raise ValueError(f"{action.value} requires no matches and no arguments")

    return VLMActionDecision(
        action=action,
        person_id=person_id,
        clarification_question=question,
        match_confidence=float(confidence),
        reason=reason.strip(),
        inspection_distance_m=distance,
        matching_ids=tuple(matching_ids),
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
        coverage: Optional[dict] = None,
        search_finished: bool = False,
        candidate_distances_m: Optional[dict[int, float]] = None,
        cropped_ids: Sequence[int] = (),
    ) -> VLMActionDecision:
        candidates = list(dict.fromkeys(candidate_ids))
        can_explore = bool(coverage and coverage.get("unsearched_cells") and not search_finished)
        actions = (VLMAction.APPROACH, VLMAction.INSPECT) if candidates else ()
        if len(candidates) >= 2:
            actions += (VLMAction.ASK_CLARIFICATION,)
        actions += (VLMAction.EXPLORE_ROOM if can_explore else VLMAction.STOP,)

        search_context = ""
        if coverage:
            search_context = (
                f"Camera coverage: {coverage['searched_percent']:.1f}% searched, "
                f"{coverage['unsearched_cells']} unsearched floor cells. "
            )
        if search_finished:
            search_context += "The planner has finished searching the mapped room. "
        elif can_explore:
            search_context += "The planner has viewpoints left to search. "
        else:
            search_context += "The planner has not reported a completed room search. "

        prompt = (
            f"Target description and any spoken clarifications: {target_description!r}.\n"
            f"Visible box IDs: {candidates}. "
            f"Estimated distances by box ID in meters: {candidate_distances_m or {}}. "
            f"Large boxes clipped by the top edge: {list(cropped_ids)}. "
            f"A confident visual match has confidence at least {confidence_threshold}. "
            f"{search_context}\n"
            "Follow this decision tree in order:\n"
            "1. Score how well each visible candidate matches the requested attributes. "
            "If a candidate reaches the confidence threshold, choose APPROACH and set "
            "args.id to the best confident match. Ignore missing details that are irrelevant "
            "to that decision. If several candidates fit equally well and you cannot select "
            "one ID, choose ASK_CLARIFICATION and ask for a distinguishing visible detail. "
            "For actions other than APPROACH and INSPECT, set match_confidence to 0. "
            "Use the latest spoken clarification to resolve conflicting details.\n"
            "2. With no confident match, decide if the current view supplies enough evidence "
            "to rule out each candidate. A clear visual mismatch counts as sufficient evidence. "
            "If a change of distance can resolve an uncertain candidate, choose INSPECT "
            "for its box ID. Choose the absolute camera-to-person distance in meters "
            f"from {MIN_INSPECTION_DISTANCE_M} to {MAX_INSPECTION_DISTANCE_M} that would "
            "best show the missing detail. Choose a smaller distance for detail or a "
            "larger distance for framing. Re-evaluation will use a later camera frame. "
            "If only legs or pants are visible and the shirt is above the top of the "
            "image, the view needs wider framing. Request a larger distance to back up. "
            "For a description about clothing, evaluate the named clothing and color. "
            "Facial features are unnecessary unless the description names a visible facial feature. "
            "For INSPECT, set args.question to null, describe the missing visual detail "
            "in reason, report confidence below the threshold, and leave the inspected ID "
            "out of matching_ids. A detail with no camera-verifiable evidence supplies "
            "no confident match.\n"
            "3. If nobody is visible or there are zero confident matches after "
            "evaluation, choose EXPLORE_ROOM when available. The planner uses map "
            "coverage to choose the next viewpoint, and a later frame restarts the tree. "
            "Choose STOP if the mapped search is exhausted or EXPLORE_ROOM is "
            "unavailable. Wait for a localized coverage report when the search state "
            "is unknown.\n"
            "Set args.id for APPROACH and INSPECT. Set args.inspection_distance_m "
            "only for INSPECT, and args.question only for ASK_CLARIFICATION. "
            "List the selected ID in matching_ids for APPROACH, and list the tied IDs "
            "for ASK_CLARIFICATION. Use null "
            "for unused fields. Set matching_ids to an empty list for EXPLORE_ROOM "
            "and STOP. Return a concise reason."
        )
        content = [{"type": "input_text", "text": prompt}]
        if candidates:
            try:
                success, encoded = cv2.imencode(
                    ".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
                )
            except cv2.error as exc:
                raise RuntimeError("Could not encode annotated frame for VLM") from exc
            if not success:
                raise RuntimeError("Could not encode annotated frame for VLM")
            image_data = base64.b64encode(encoded.tobytes()).decode("ascii")
            content.append({
                "type": "input_image",
                "image_url": "data:image/jpeg;base64," + image_data,
                "detail": "high",
            })

        response = self.client.responses.create(
            model=self.model,
            store=False,
            input=[{"role": "user", "content": content}],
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
                                "enum": [action.value for action in actions],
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
                                    "inspection_distance_m": {
                                        "anyOf": [{"type": "number"}, {"type": "null"}],
                                    },
                                    "question": {
                                        "anyOf": [
                                            {"type": "string"},
                                            {"type": "null"},
                                        ]
                                    },
                                },
                                "required": ["id", "question", "inspection_distance_m"],
                                "additionalProperties": False,
                            },
                            "match_confidence": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "matching_ids": {"type": "array", "items": {"type": "integer"}},
                            "reason": {"type": "string"},
                        },
                        "required": [
                            "action",
                            "args",
                            "match_confidence",
                            "matching_ids",
                            "reason",
                        ],
                        "additionalProperties": False,
                    },
                }
            },
        )
        if not response.output_text:
            raise ValueError("VLM returned no structured action decision")

        decision = parse_action_decision(
            response.output_text,
            candidate_ids,
            confidence_threshold,
            allowed_actions=actions,
        )
        if decision.action is VLMAction.INSPECT and decision.person_id in cropped_ids:
            return replace(
                decision,
                inspection_distance_m=framing_standoff(
                    decision.inspection_distance_m,
                    (candidate_distances_m or {}).get(decision.person_id),
                ),
                retreat_for_framing=True,
            )
        return decision
