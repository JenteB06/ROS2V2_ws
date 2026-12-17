#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test Human.json vision tasks zonder robotbewegingen.

Plaats dit bestand naast pvc_bbox_reference_inspection.py en
Human_vision_test.json. Bij gripper-taken simuleert de gebruiker de robot.
Een wait_for_user na kalibratie wordt alleen uitgevoerd als die kalibratie in
Human_vision_test.json daadwerkelijk new_calibration=true heeft.
"""
from __future__ import annotations

import json
from pathlib import Path

from pvc_bbox_reference_inspection import execute_vision_task

TASK_FILE = Path(__file__).with_name("Human_vision_test.json")
VISION_TASKS = {
    "calibrate_pickup",
    "calibrate_assembly",
    "set_item_layout",
    "vision_verify_pickup",
    "vision_verify_assembly",
    "vision_final_check",
}


def simulate_gripper(task: dict, line: int) -> None:
    if set(task) != {"task", "action"} or task["action"] not in {"open", "close"}:
        raise ValueError('gripper vereist action "open" of "close".')

    message = (
        "Haal het gevraagde onderdeel handmatig van pickup weg."
        if task["action"] == "close"
        else "Leg het gevraagde onderdeel handmatig op de assembly-positie."
    )
    input(f"\n[HANDMATIGE GRIJPER — regel {line}]\n{message}\nDruk Enter als klaar...")


def requested_calibrations(tasks: list[dict]) -> dict[str, bool]:
    """Lees vooraf welke stationkalibraties werkelijk aangevraagd zijn."""
    requested = {"pickup": False, "assembly": False}
    names = {
        "calibrate_pickup": "pickup",
        "calibrate_assembly": "assembly",
    }

    for line, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            continue
        station = names.get(task.get("task"))
        if station is None:
            continue
        if type(task.get("new_calibration")) is not bool:
            raise ValueError(
                f"Regel {line}: {task.get('task')} vereist "
                "new_calibration: true of false."
            )
        requested[station] = task["new_calibration"]

    return requested


def main() -> int:
    if not TASK_FILE.exists():
        print(f"[fout] Bestand niet gevonden: {TASK_FILE}")
        return 2

    print(f"[info] Takenbestand: {TASK_FILE.resolve()}")
    tasks = json.loads(TASK_FILE.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        print("[fout] Human_vision_test.json moet een JSON-lijst zijn.")
        return 2

    try:
        calibration_requested = requested_calibrations(tasks)
    except ValueError as error:
        print(json.dumps({"status": "fout", "error": str(error)}, ensure_ascii=False, indent=2))
        return 2

    for line, task in enumerate(tasks, start=1):
        if not isinstance(task, dict):
            print(f"[fout] Regel {line} is geen JSON-object.")
            return 2

        task_name = task.get("task")
        try:
            if task_name == "wait_for_user":
                station = task.get("after_calibration")
                message = task.get("message")
                if station not in {"pickup", "assembly"} or not isinstance(message, str):
                    raise ValueError(
                        'wait_for_user vereist "after_calibration": "pickup" of "assembly" '
                        'en een tekstveld "message".'
                    )

                if not calibration_requested[station]:
                    print(
                        f"[skip] Regel {line}: {station} heeft new_calibration=false; "
                        "wachtstap overgeslagen."
                    )
                    continue

                input(f"\n[ACTIE NODIG — regel {line}]\n{message}\nDruk Enter als klaar...")
                print(json.dumps({"line": line, "status": "ok", "task": task_name}, ensure_ascii=False))
                continue

            if task_name == "gripper":
                simulate_gripper(task, line)
                print(json.dumps({"line": line, "status": "ok", "task": task_name}, ensure_ascii=False))
                continue

            if task_name not in VISION_TASKS:
                print(f"[skip] Regel {line}: {task_name!r} is geen vision-testtaak.")
                continue

            result = execute_vision_task(task)
            print(json.dumps({"line": line, "status": "ok", "result": result}, ensure_ascii=False, indent=2))

        except Exception as error:
            print(json.dumps({"line": line, "status": "fout", "error": str(error)}, ensure_ascii=False, indent=2))
            return 1

    print("\n[ok] Visiontest voltooid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
