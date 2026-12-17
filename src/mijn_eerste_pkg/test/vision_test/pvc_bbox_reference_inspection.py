#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Inspecteer assembly en pickup met twee vaste Daheng-camera's.

Druk op Run: beide camera's maken één foto, voeren YOLO-inferentie uit en
schrijven per station een resultaatfoto + JSON. Elke camera heeft een eigen
referentie-bestand.

Kalibratie (eenmalig): leg beide kanten correct neer, zet beide CALIBRATE_*
waarden hieronder op True, druk Run en zet ze daarna weer op False.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent

import cv2
import numpy as np
from PIL import Image
from inference_sdk import InferenceConfiguration, InferenceHTTPClient

try:
    import gxipy as gx
except ImportError:
    gx = None

# ===== ROBoflow =====
API_KEY = os.getenv("ROBOFLOW_API_KEY", "we6jEvTEUhDhXeIFEXZd")
WORKSPACE_NAME = "smartmanufacturingpt2"
WORKFLOW_ID = "visiondetectionpipes-1-rfdetr-small-t1-vvisiondetectionpipes-1-rfdetr-small-t1-logic"
CONFIDENCE_THRESHOLD = 0.30
PVC_CLASS = "pvcgeplaats"
PLANK_CLASS = "plankgeplaats"

# ===== TWEE VASTE CAMERA'S =====
# Vul hier het serienummer van de pickup-camera in. Met twee aangesloten
# camera's mag deze waarde NIET None zijn.
ASSEMBLY_CAMERA_SERIAL = "KA0210120223"
PICKUP_CAMERA_SERIAL = "KA0210120220"

# Bij elke Run worden automatisch beide stations gecontroleerd.
RUN_ASSEMBLY = True
RUN_PICKUP = True

# Alleen tijdelijk op True zetten wanneer je opnieuw kalibreert met een
# volledig correcte opstelling. Daarna altijd terugzetten op False.
CALIBRATE_ASSEMBLY_ON_RUN = False
CALIBRATE_PICKUP_ON_RUN = False

# Toleranties per station. Pickup-buizen liggen los; daarom is daar meer
# horizontale speling toegestaan dan bij de vastgeklemd liggende assembly-kant.
ASSEMBLY_POSITION_TOLERANCE_X_PX = 20
ASSEMBLY_POSITION_TOLERANCE_Y_PX = 20
# Assembly gebruikt alleen deze cirkelafstand, zoals in de oude werkende
# versie. De camera en onderdelen liggen daar vast; extra X/Y-matchgrenzen
# zijn niet nodig en kunnen een juiste match onnodig blokkeren.
ASSEMBLY_MATCH_DISTANCE_PX = 100
ASSEMBLY_PIPE_LENGTH_TOLERANCE_PERCENT = 3.0

PICKUP_POSITION_TOLERANCE_X_PX = 25
# Pickup-buizen liggen los en mogen daarom beperkt hoger/lager liggen.
PICKUP_POSITION_TOLERANCE_Y_PX = 30
# Alleen voor het koppelen aan een referentiepositie. Een buis op een andere
# rij mag niet aan bijvoorbeeld 'midden links' worden gekoppeld.
PICKUP_MATCH_X_PX = 100
PICKUP_MATCH_Y_PX = 70
PICKUP_MATCH_DISTANCE_PX = 140
PICKUP_PIPE_LENGTH_TOLERANCE_PERCENT = 6.0

# Planken liggen vast: de tolerantie blijft bewust klein. De grotere
# matchafstand zorgt alleen voor een duidelijke melding 'verkeerd_geplaatst'.
PICKUP_BOARD_POSITION_TOLERANCE_X_PX = 30
PICKUP_BOARD_POSITION_TOLERANCE_Y_PX = 20
PICKUP_BOARD_MATCH_DISTANCE_PX = 180

# Extra controle voor een buis die scheef ligt. De bounding box van een
# horizontale buis wordt dan veel hoger dan in de referentiefoto. Dit is
# onafhankelijk van de tolerantie voor het middelpunt: een losse buis mag
# iets verschuiven, maar niet sterk gedraaid liggen.
ASSEMBLY_CROSS_SIZE_TOLERANCE_PERCENT = 25.0
PICKUP_CROSS_SIZE_TOLERANCE_PERCENT = 30.0

BOARD_LENGTH_TOLERANCE_PERCENT = 12.0

# Per Run wordt één duidelijke map gemaakt met alleen:
# - assembly_inspection.png
# - pickup_inspection.png
# - inspection_result.json
# De losse, onbewerkte camerafoto's en twee losse station-JSON-bestanden
# worden niet opgeslagen, zodat de map niet onnodig snel volloopt.
OUTPUT_DIR = BASE_DIR / "inspection_results"

# ===== KOPPELING MET DE ROBOT =====
# De robotbesturing roept twee functies aan:
#   1. request_transfer(...) vóór de robot het onderdeel oppakt.
#   2. confirm_transfer(action_id) nadat de robot het onderdeel heeft geplaatst.
#
# Dit bestand onthoudt open en afgeronde acties. Daardoor kan de robot na elke
# plaatsing stoppen bij een fout en pas daarna naar de volgende actie gaan.
ACTION_STATE_FILE = BASE_DIR / "robot_transfer_state.json"

# Alleen voor handmatig testen. Laat op None staan bij gebruik vanuit de
# algemene robotcode.
TEST_ROBOT_REQUEST: dict | None = None
TEST_ROBOT_CONFIRM_ACTION_ID: str | None = None

# De manier waarop Bas later een signaal verstuurt (rechtstreeks Python,
# PLC, socket, REST of bestand) verandert de functies hieronder niet.

# ===== FLEXIBELE ONDERDELEN VOOR human.json =====
# De vaste pixelposities komen uit de twee referentie-bestanden. De koppeling
# tussen een onderdeel-ID (bijv. 800_mm of 390mm_1) en die posities wordt NIET
# in deze code vastgezet. Die wordt bij een nieuwe kalibratie als parameter in
# human.json doorgegeven en opgeslagen in dit bestand.
#
# Daardoor mag de gebruiker later een andere opbouwvolgorde kiezen zonder de
# Python-code te wijzigen.
ITEM_LAYOUT_FILE = BASE_DIR / "vision_item_layout.json"

# In human.json is phase optioneel:
# - "available" (standaard): vóór de grijper sluit; onderdeel moet aanwezig zijn.
# - "picked": na de grijper sluit; onderdeel moet op pickup verdwenen zijn.
# De assembly-verificatie hoort na openen van de grijper te komen.

client = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com", api_key=API_KEY,
).configure(InferenceConfiguration(api_key_transport="header"))


@dataclass(frozen=True)
class Station:
    name: str
    serial: str
    reference_file: Path
    calibrate: bool


ASSEMBLY = Station(
    "assembly",
    ASSEMBLY_CAMERA_SERIAL,
    BASE_DIR / "bbox_reference_assembly.json",
    CALIBRATE_ASSEMBLY_ON_RUN,
)

PICKUP = Station(
    "pickup",
    PICKUP_CAMERA_SERIAL,
    BASE_DIR / "bbox_reference_pickup.json",
    CALIBRATE_PICKUP_ON_RUN,
)


@dataclass
class CameraConfig:
    serial: str
    width: int = 2592
    height: int = 1944
    exposure_us: float = 52500.0
    gain_db: float = 0.0
    warmup_frames: int = 5


class DahengCamera:
    def __init__(self, config: CameraConfig):
        self.config = config
        self.manager = None
        self.camera = None

    def set_feature(self, name: str, value) -> None:
        try:
            feature = getattr(self.camera, name, None)
            if feature is not None and hasattr(feature, "set"):
                feature.set(value)
        except Exception as error:
            print(f"[warn] {self.config.serial}: {name} niet ingesteld: {error}")

    def open(self):
        if gx is None:
            raise RuntimeError("gxipy ontbreekt. Installeer de Daheng Galaxy SDK en gxipy.")
        self.manager = gx.DeviceManager()
        count, devices = self.manager.update_device_list()
        available = [str(device.get("sn", "")) for device in devices]
        if self.config.serial is None:
            if count != 1:
                raise RuntimeError(
                    "Pickup-camera is niet eenduidig te kiezen. Sluit één camera aan, "
                    "of vul PICKUP_CAMERA_SERIAL in. "
                    f"Gevonden: {', '.join(available) or 'geen'}"
                )
            self.camera = self.manager.open_device_by_index(1)
            print(f"[info] pickup: enige aangesloten camera gebruikt: {available[0]}")
        else:
            if self.config.serial not in available:
                raise RuntimeError(
                    f"Camera '{self.config.serial}' niet gevonden. Gevonden: {', '.join(available) or 'geen'}"
                )
            self.camera = self.manager.open_device_by_sn(self.config.serial)
        self.set_feature("OffsetX", 0)
        self.set_feature("OffsetY", 0)
        self.set_feature("Width", self.config.width)
        self.set_feature("Height", self.config.height)
        try:
            self.camera.TriggerMode.set(gx.GxSwitchEntry.OFF)
            self.camera.ExposureAuto.set(gx.GxAutoEntry.OFF)
            self.camera.GainAuto.set(gx.GxAutoEntry.OFF)
        except Exception:
            pass
        self.set_feature("ExposureTime", self.config.exposure_us)
        self.set_feature("Gain", self.config.gain_db)
        return self

    def grab(self) -> np.ndarray | None:
        raw = self.camera.data_stream[0].get_image(timeout=2000)
        if raw is None or raw.get_status() != gx.GxFrameStatusList.SUCCESS:
            return None
        rgb = raw.convert("RGB")
        array = rgb.get_numpy_array() if rgb is not None else None
        return None if array is None else cv2.cvtColor(array, cv2.COLOR_RGB2BGR)

    def __enter__(self):
        self.open()
        self.camera.stream_on()
        return self

    def __exit__(self, *_):
        try:
            self.camera.stream_off()
        except Exception:
            pass
        try:
            self.camera.close_device()
        except Exception:
            pass
        self.camera = None
        self.manager = None


def capture(station: Station) -> np.ndarray:
    """Maak één foto, maar sla het onbewerkte camerabeeld niet apart op."""
    with DahengCamera(CameraConfig(serial=station.serial)) as camera:
        frame = None
        for _ in range(camera.config.warmup_frames):
            frame = camera.grab()
    if frame is None:
        raise RuntimeError(f"{station.name}: geen bruikbaar beeld ontvangen.")
    return frame


def normalise(value: object) -> str:
    return "".join(c for c in str(value).lower() if c.isalnum())


def class_name(value: object) -> str | None:
    value = normalise(value)
    if value in {"pvcgeplaats", "pvcgeplaatst"}:
        return PVC_CLASS
    if value in {"plankgeplaats", "plankgeplaatst"}:
        return PLANK_CLASS
    return None


def prediction_list(value: object) -> list[dict] | None:
    if isinstance(value, list) and value and isinstance(value[0], dict):
        if all(key in value[0] for key in ("x", "y", "width", "height")):
            return value
    if isinstance(value, dict):
        for child in value.values():
            found = prediction_list(child)
            if found is not None:
                return found
    if isinstance(value, list):
        for child in value:
            found = prediction_list(child)
            if found is not None:
                return found
    return None


def infer(frame: np.ndarray) -> list[dict]:
    """Voer YOLO-inferentie uit op het camerabeeld in het geheugen."""
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    result = client.run_workflow(
        workspace_name=WORKSPACE_NAME, workflow_id=WORKFLOW_ID,
        images={"image": image}, use_cache=True,
    )
    detections = []
    for prediction in prediction_list(result) or []:
        kind = class_name(prediction.get("class", ""))
        confidence = float(prediction.get("confidence", 0))
        if kind is None or confidence < CONFIDENCE_THRESHOLD:
            continue
        try:
            x, y = float(prediction["x"]), float(prediction["y"])
            width, height = float(prediction["width"]), float(prediction["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if width > 0 and height > 0:
            detections.append({"class": kind, "x": x, "y": y,
                               "width": width, "height": height, "confidence": confidence})
    return detections


def length(box: dict) -> float:
    return max(float(box["width"]), float(box["height"]))


def direction(box: dict) -> str:
    return "horizontal" if box["width"] >= box["height"] else "vertical"


def cross_size(box: dict) -> float:
    """De korte zijde van de YOLO-box: hoogte bij horizontale buizen."""
    return min(float(box["width"]), float(box["height"]))


def reference_item(name: str, box: dict) -> dict:
    return {"name": name, "class": box["class"], "x": round(box["x"], 2),
            "y": round(box["y"], 2), "width": round(box["width"], 2),
            "height": round(box["height"], 2), "length_px": round(length(box), 2),
            "cross_size_px": round(cross_size(box), 2),
            "orientation": direction(box)}


def make_reference(station: Station, detections: list[dict]) -> dict:
    pipes = [box for box in detections if box["class"] == PVC_CLASS]
    boards = sorted([box for box in detections if box["class"] == PLANK_CLASS], key=lambda box: box["y"])
    if len(pipes) != 4 or len(boards) != 2:
        raise RuntimeError(f"{station.name}: kalibratie verwacht 4 PVC-buizen en 2 planken; vond {len(pipes)} PVC en {len(boards)} planken.")

    objects = [reference_item("bovenste plank", boards[0])]
    if station.name == "assembly":
        vertical = [box for box in pipes if direction(box) == "vertical"]
        horizontal = [box for box in pipes if direction(box) == "horizontal"]
        if len(vertical) != 1 or len(horizontal) != 3:
            raise RuntimeError("Assembly verwacht 1 verticale en 3 horizontale PVC-buizen.")
        bottom = max(horizontal, key=lambda box: box["y"])
        top = sorted([box for box in horizontal if box is not bottom], key=lambda box: box["x"])
        objects += [reference_item("boven links", top[0]), reference_item("boven rechts", top[1]),
                    reference_item("midden", vertical[0]), reference_item("onder", bottom)]
    else:
        # Pickup: benoem de vier vaste PVC-posities duidelijk op basis van
        # hun verticale rij en daarna links/rechts binnen dezelfde rij.
        # Verwacht: 1 boven, 2 in het midden (links/rechts), 1 onder.
        rows: list[list[dict]] = []
        for box in sorted(pipes, key=lambda item: item["y"]):
            if not rows or abs(box["y"] - np.mean([item["y"] for item in rows[-1]])) > 80:
                rows.append([box])
            else:
                rows[-1].append(box)

        if len(rows) != 3 or len(rows[0]) != 1 or len(rows[1]) != 2 or len(rows[2]) != 1:
            raise RuntimeError(
                "Pickup verwacht 1 PVC-buis boven, 2 PVC-buizen in het midden "
                f"en 1 PVC-buis onder; gevonden rijen: {[len(row) for row in rows]}."
            )

        boven = rows[0][0]
        midden_links, midden_rechts = sorted(rows[1], key=lambda box: box["x"])
        onder = rows[2][0]
        objects += [
            reference_item("boven", boven),
            reference_item("midden links", midden_links),
            reference_item("midden rechts", midden_rechts),
            reference_item("onder", onder),
        ]
    objects.append(reference_item("onderste plank", boards[1]))
    return {"station": station.name, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"), "objects": objects}


def load_reference(path: Path) -> dict:
    if not path.exists():
        raise RuntimeError(f"Referentie ontbreekt: {path}. Kalibreer eerst dit station.")
    return json.loads(path.read_text(encoding="utf-8"))


def tolerances(station_name: str) -> tuple[float, float, float, float]:
    """Geef de PVC-toleranties terug voor assembly of pickup."""
    if station_name == "pickup":
        return (
            PICKUP_POSITION_TOLERANCE_X_PX,
            PICKUP_POSITION_TOLERANCE_Y_PX,
            PICKUP_MATCH_DISTANCE_PX,
            PICKUP_PIPE_LENGTH_TOLERANCE_PERCENT,
        )
    return (
        ASSEMBLY_POSITION_TOLERANCE_X_PX,
        ASSEMBLY_POSITION_TOLERANCE_Y_PX,
        ASSEMBLY_MATCH_DISTANCE_PX,
        ASSEMBLY_PIPE_LENGTH_TOLERANCE_PERCENT,
    )


def comparison_limits(station_name: str, object_class: str) -> tuple[float, float, float, float]:
    """Geef positie-, match-, lengte- en dikte-toleranties per object terug."""
    position_x, position_y, match_distance, pipe_length = tolerances(station_name)
    if object_class == PLANK_CLASS:
        if station_name == "pickup":
            return (
                PICKUP_BOARD_POSITION_TOLERANCE_X_PX,
                PICKUP_BOARD_POSITION_TOLERANCE_Y_PX,
                PICKUP_BOARD_MATCH_DISTANCE_PX,
                BOARD_LENGTH_TOLERANCE_PERCENT,
            )
        return (
            ASSEMBLY_POSITION_TOLERANCE_X_PX,
            ASSEMBLY_POSITION_TOLERANCE_Y_PX,
            ASSEMBLY_MATCH_DISTANCE_PX,
            BOARD_LENGTH_TOLERANCE_PERCENT,
        )
    return position_x, position_y, match_distance, pipe_length


def cross_size_tolerance(station_name: str) -> float:
    return PICKUP_CROSS_SIZE_TOLERANCE_PERCENT if station_name == "pickup" else ASSEMBLY_CROSS_SIZE_TOLERANCE_PERCENT


def assign(references: list[dict], detections: list[dict], station_name: str) -> tuple[dict[int, int], set[int]]:
    """Koppel alleen detecties die werkelijk dichtbij een referentie liggen.

    Elke actuele YOLO-box mag maar aan één referentie gekoppeld worden. Pickup
    heeft een ruimere matchafstand omdat de buizen daar niet zijn vastgeklemd.
    """
    candidates = []
    for ri, reference in enumerate(references):
        for di, detection in enumerate(detections):
            if reference["class"] != detection["class"]:
                continue

            dx = abs(reference["x"] - detection["x"])
            dy = abs(reference["y"] - detection["y"])
            distance = float(np.hypot(dx, dy))
            _, _, match_distance_px, _ = comparison_limits(station_name, reference["class"])

            if reference["class"] == PVC_CLASS:
                if station_name == "pickup":
                    # Pickup heeft meerdere horizontale opslagrijen. Een buis mag
                    # alleen met een referentie op dezelfde rij worden gekoppeld.
                    if dx > PICKUP_MATCH_X_PX or dy > PICKUP_MATCH_Y_PX:
                        continue

            if distance <= match_distance_px:
                candidates.append((distance, ri, di))

    matches, used = {}, set()
    for _, ri, di in sorted(candidates):
        if ri not in matches and di not in used:
            matches[ri] = di
            used.add(di)
    return matches, used


def unexpected_object_info(detection: dict, references: list[dict]) -> dict:
    """Geef een duidelijke omschrijving van een niet-gekoppeld object.

    Dit geldt voor zowel assembly als pickup: het object wordt niet aan een
    vaste plek toegewezen, maar komt terug als 'onverwachte positie'. De
    800 mm-buis is aan de boxlengte betrouwbaar te herkennen; 360 en 390 mm
    worden bewust samen als korte buis gemeld.
    """
    if detection["class"] == PLANK_CLASS:
        return {"object": "plank", "vermoedelijk_type": "plank"}

    pvc_lengths = [ref["length_px"] for ref in references if ref["class"] == PVC_CLASS]
    long_reference = max(pvc_lengths)
    short_reference = max(value for value in pvc_lengths if value != long_reference)
    midpoint = (long_reference + short_reference) / 2

    if length(detection) >= midpoint:
        object_type = "lange PVC-buis (waarschijnlijk 800 mm)"
    else:
        object_type = "korte PVC-buis (360 mm of 390 mm)"

    return {"object": "PVC-buis", "vermoedelijk_type": object_type}


def inspect(reference: dict, detections: list[dict]) -> dict:
    station_name = reference.get("station", "assembly")
    references = reference["objects"]
    matches, used = assign(references, detections, station_name)
    pipe_errors, board_errors = [], []
    for ri, expected in enumerate(references):
        errors = pipe_errors if expected["class"] == PVC_CLASS else board_errors
        if ri not in matches:
            errors.append({"positie": expected["name"], "fout": "ontbreekt"})
            continue

        found = detections[matches[ri]]
        position_x_tol, position_y_tol, _, length_tolerance = comparison_limits(
            station_name, expected["class"]
        )
        dx, dy = abs(found["x"] - expected["x"]), abs(found["y"] - expected["y"])
        if dx > position_x_tol or dy > position_y_tol:
            errors.append({"positie": expected["name"], "fout": "verkeerd_geplaatst",
                           "afwijking_x_px": round(dx, 1), "afwijking_y_px": round(dy, 1)})

        difference = abs(length(found) - expected["length_px"]) / expected["length_px"] * 100
        if direction(found) != expected["orientation"] or difference > length_tolerance:
            errors.append({"positie": expected["name"], "fout": "verkeerde_grootte",
                           "gemeten_lengte_px": round(length(found), 1),
                           "verwachte_lengte_px": expected["length_px"],
                           "afwijking_percent": round(difference, 1)})

        # Alleen voor PVC: een scheef gedraaide horizontale buis krijgt een
        # grotere YOLO-boxhoogte. Dit vangt draaien op dat bij alleen x/y en
        # lengte nog ten onrechte goedgekeurd zou worden.
        if expected["class"] == PVC_CLASS:
            expected_cross = expected.get("cross_size_px", min(expected["width"], expected["height"]))
            cross_difference = abs(cross_size(found) - expected_cross) / expected_cross * 100
            if cross_difference > cross_size_tolerance(station_name):
                errors.append({"positie": expected["name"], "fout": "gedraaid",
                               "gemeten_dikte_px": round(cross_size(found), 1),
                               "verwachte_dikte_px": round(expected_cross, 1),
                               "afwijking_percent": round(cross_difference, 1)})
    for di, detection in enumerate(detections):
        if di in used:
            continue
        compatible = [ref for ref in references if ref["class"] == detection["class"]]
        nearest = min(compatible, key=lambda ref: np.hypot(ref["x"] - detection["x"], ref["y"] - detection["y"]))
        distance = float(np.hypot(nearest["x"] - detection["x"], nearest["y"] - detection["y"]))
        errors = pipe_errors if detection["class"] == PVC_CLASS else board_errors

        # Een niet-gekoppeld object hoort niet bij een vaste positie. Geef
        # wel type-informatie terug, zodat de operator weet wat er los ligt.
        details = unexpected_object_info(detection, references)
        errors.append({
            "positie": "onverwachte positie",
            "fout": "object_op_onverwachte_plek",
            **details,
            "dichtstbijzijnde_referentie": nearest["name"],
            "afstand_tot_referentie_px": round(distance, 1),
            "gemeten_lengte_px": round(length(detection), 1),
        })
    return {"buizen_correct_geplaatst": not pipe_errors, "verkeerde_buizen": pipe_errors,
            "planken_correct_geplaatst": not board_errors, "verkeerde_planken": board_errors}


def save_result(station: Station, frame: np.ndarray, detections: list[dict], status: dict,
                run_dir: Path) -> Path:
    """Sla één duidelijke resultaatfoto per station op."""
    image = frame.copy()
    for box in detections:
        x1, y1 = int(box["x"] - box["width"] / 2), int(box["y"] - box["height"] / 2)
        x2, y2 = int(box["x"] + box["width"] / 2), int(box["y"] + box["height"] / 2)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
    correct = status["buizen_correct_geplaatst"] and status["planken_correct_geplaatst"]
    label = f"{station.name.upper()}: " + ("CORRECT GEPLAATST" if correct else "NIET CORRECT GEPLAATST")
    colour = (0, 180, 0) if correct else (0, 0, 255)
    height = image.shape[0]
    cv2.rectangle(image, (15, height - 65), (1200, height - 15), (0, 0, 0), -1)
    cv2.putText(image, label, (28, height - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2)
    image_path = run_dir / f"{station.name}_inspection.png"
    if not cv2.imwrite(str(image_path), image):
        raise RuntimeError(f"{station.name}: resultaatfoto kon niet worden opgeslagen.")
    return image_path


def run_station(station: Station, run_dir: Path) -> dict:
    frame = capture(station)
    detections = infer(frame)
    print(f"[info] {station.name}: {len(detections)} relevante detecties")
    if station.calibrate:
        station.reference_file.write_text(
            json.dumps(make_reference(station, detections), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[info] {station.name}: referentie opgeslagen: {station.reference_file}")
        return {"gekalibreerd": True}
    status = inspect(load_reference(station.reference_file), detections)
    image_path = save_result(station, frame, detections, status, run_dir)
    print(f"[info] {station.name}: resultaatfoto: {image_path}")
    return status


def component_error_key(component: str) -> str:
    if component == "PVC-buis":
        return "verkeerde_buizen"
    if component == "plank":
        return "verkeerde_planken"
    raise ValueError('component moet "PVC-buis" of "plank" zijn.')


def position_status(station_status: dict, position: str, component: str) -> dict:
    """Geef de inspectiestatus van één specifieke positie terug."""
    errors = [
        error for error in station_status[component_error_key(component)]
        if error.get("positie") == position
    ]
    return {
        "positie": position,
        "component": component,
        "correct": not errors,
        "fouten": errors,
    }


def load_action_state() -> dict:
    if not ACTION_STATE_FILE.exists():
        return {"open_action": None, "history": []}
    return json.loads(ACTION_STATE_FILE.read_text(encoding="utf-8"))


def save_action_state(state: dict) -> None:
    ACTION_STATE_FILE.write_text(
        json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_single_station(station: Station, action_id: str, phase: str) -> tuple[dict, Path]:
    """Inspecteer één station en bewaar de foto bij één robotactie."""
    run_dir = OUTPUT_DIR / f"action_{action_id}" / phase
    run_dir.mkdir(parents=True, exist_ok=True)
    status = run_station(station, run_dir)
    return status, run_dir


def request_transfer(
    action_id: str,
    component: str,
    pickup_position: str,
    assembly_position: str,
) -> dict:
    """Controleer vóór het oppakken of het gevraagde onderdeel beschikbaar is.

    Bas roept deze functie aan vóór de robot beweegt. Alleen bij
    ``robot_mag_oppakken: true`` mag de robot verdergaan.
    """
    component_error_key(component)
    state = load_action_state()
    if state.get("open_action") is not None:
        raise RuntimeError("Er is al een open robotactie. Bevestig of annuleer die eerst.")

    action_id = str(action_id).strip() or time.strftime("action_%Y%m%d_%H%M%S")
    pickup_status, run_dir = run_single_station(PICKUP, action_id, "before_pickup")
    assembly_status, _ = run_single_station(ASSEMBLY, action_id, "before_pickup")
    pickup_item = position_status(pickup_status, pickup_position, component)
    assembly_item = position_status(assembly_status, assembly_position, component)

    # Bron moet correct gevuld zijn; doel moet nog leeg zijn. Hierdoor kan de
    # robot niet per ongeluk op een bezette of fout gevulde assembly-positie
    # plaatsen.
    source_available = pickup_item["correct"]
    target_free = any(error.get("fout") == "ontbreekt" for error in assembly_item["fouten"])
    available = source_available and target_free

    action = {
        "action_id": action_id,
        "component": component,
        "pickup_position": pickup_position,
        "assembly_position": assembly_position,
        "requested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pickup_before": pickup_item,
        "robot_mag_oppakken": available,
        "status": "WACHT_OP_OPPAK_VERIFICATIE" if available else "GEBLOKKEERD",
    }
    if available:
        state["open_action"] = action
        save_action_state(state)

    result = {
        "actie": action,
        "pickup": {
            "status": "BESCHIKBAAR" if source_available else "NIET_BESCHIKBAAR",
            "positie": pickup_position,
            "correct": source_available,
            "fouten": pickup_item["fouten"],
        },
        "assembly_doel": {
            "status": "VRIJ" if target_free else "NIET_VRIJ",
            "positie": assembly_position,
            "correct": target_free,
            "fouten": assembly_item["fouten"],
        },
        "robot_mag_oppakken": available,
        "resultaatmap": str(run_dir),
    }
    (run_dir / "request_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def get_open_action(action_id: str) -> tuple[dict, dict]:
    """Laad en valideer de actie die de robot momenteel uitvoert."""
    state = load_action_state()
    action = state.get("open_action")
    if action is None:
        raise RuntimeError("Geen open robotactie gevonden.")
    if action["action_id"] != str(action_id):
        raise RuntimeError(f"Open actie is '{action['action_id']}', niet '{action_id}'.")
    return state, action


def verify_pickup(action_id: str) -> dict:
    """Controleer direct NA sluiten van de grijper of het onderdeel weg is.

    Alleen wanneer ``robot_mag_naar_assembly`` true is, mag de robot naar de
    assembly-kant rijden. Deze functie hoort dus in human.json direct na de
    greepbeweging en vóór de verplaatsing naar assembly.
    """
    state, action = get_open_action(action_id)
    if action["status"] not in {"WACHT_OP_OPPAK_VERIFICATIE", "FOUT_OPPAKKEN"}:
        raise RuntimeError(f"Actie '{action_id}' is niet klaar voor pickup-verificatie.")

    pickup_status, run_dir = run_single_station(PICKUP, action_id, "after_pickup")
    pickup_item = position_status(pickup_status, action["pickup_position"], action["component"])
    correctly_picked = any(error.get("fout") == "ontbreekt" for error in pickup_item["fouten"])

    action["pickup_verified_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    action["status"] = "WACHT_OP_ASSEMBLY_VERIFICATIE" if correctly_picked else "FOUT_OPPAKKEN"
    state["open_action"] = action
    save_action_state(state)

    result = {
        "actie_id": action_id,
        "pickup": {
            "status": "GOED_OPGEPAKT" if correctly_picked else "NIET_GOED_OPGEPAKT",
            "positie": action["pickup_position"],
            "correct": correctly_picked,
            "fouten": pickup_item["fouten"],
        },
        "robot_mag_naar_assembly": correctly_picked,
        "resultaatmap": str(run_dir),
    }
    (run_dir / "pickup_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def verify_assembly(action_id: str) -> dict:
    """Controleer direct NA plaatsen of het onderdeel correct is gemonteerd.

    Alleen wanneer ``robot_mag_door`` true is, mag de volgende taak starten.
    Een fout laat de actie open staan, zodat dezelfde verificatie herhaald kan
    worden of de algemene code de actie expliciet kan annuleren.
    """
    state, action = get_open_action(action_id)
    if action["status"] not in {"WACHT_OP_ASSEMBLY_VERIFICATIE", "FOUT_PLAATSEN"}:
        raise RuntimeError(f"Actie '{action_id}' is niet klaar voor assembly-verificatie.")

    assembly_status, run_dir = run_single_station(ASSEMBLY, action_id, "after_placement")
    assembly_item = position_status(assembly_status, action["assembly_position"], action["component"])
    correctly_placed = assembly_item["correct"]

    result = {
        "actie": {**action, "assembly_verified_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "assembly": {
            "status": "GOED_GEPLAATST" if correctly_placed else "NIET_GOED_GEPLAATST",
            "positie": action["assembly_position"],
            "correct": correctly_placed,
            "fouten": assembly_item["fouten"],
        },
        "actie_correct": correctly_placed,
        "robot_mag_door": correctly_placed,
        "resultaatmap": str(run_dir),
    }
    (run_dir / "assembly_verification.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if correctly_placed:
        state["history"].append(result)
        state["open_action"] = None
    else:
        action["status"] = "FOUT_PLAATSEN"
        state["open_action"] = action
    save_action_state(state)
    return result


def cancel_transfer(action_id: str, reason: str = "geannuleerd") -> dict:
    """Annuleer een open actie na een fout of een noodstop."""
    state, action = get_open_action(action_id)
    result = {
        "actie": {**action, "cancelled_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        "status": "GEANNULEERD",
        "reden": reason,
    }
    state["history"].append(result)
    state["open_action"] = None
    save_action_state(state)
    return result


def confirm_transfer(action_id: str) -> dict:
    """Oude gecombineerde interface; gebruik liever verify_pickup/verify_assembly."""
    pickup = verify_pickup(action_id)
    if not pickup["robot_mag_naar_assembly"]:
        return pickup
    return verify_assembly(action_id)


def calibrate_station(station_name: str) -> dict:
    """Kalibreer één station vanuit een expliciete human.json-taak."""
    stations = {"pickup": PICKUP, "assembly": ASSEMBLY}
    if station_name not in stations:
        raise ValueError('station moet "pickup" of "assembly" zijn.')
    station = stations[station_name]
    frame = capture(station)
    detections = infer(frame)
    reference = make_reference(station, detections)
    station.reference_file.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"station": station_name, "gekalibreerd": True, "referentie": str(station.reference_file)}


def reference_positions(station: Station) -> set[str]:
    return {item["name"] for item in load_reference(station.reference_file)["objects"]}


def save_item_layout(items: list[dict]) -> dict:
    """Sla de door de gebruiker gekozen onderdeel-naar-positie indeling op.

    Elke invoer heeft: id, type (buis/plank), pickup en assembly. Daardoor is
    bijvoorbeeld 800_mm niet permanent gekoppeld aan 'boven' of 'onder'.
    """
    if not isinstance(items, list) or not items:
        raise ValueError('calibration vereist een niet-lege lijst "items".')

    pickup_positions = reference_positions(PICKUP)
    assembly_positions = reference_positions(ASSEMBLY)
    layout: dict[str, dict] = {}
    used_pickup, used_assembly = set(), set()

    for raw in items:
        item_id = str(raw.get("id", "")).strip()
        kind = str(raw.get("type", "")).strip().lower()
        pickup = str(raw.get("pickup", "")).strip()
        assembly = str(raw.get("assembly", "")).strip()
        if not item_id or kind not in {"buis", "plank"} or not pickup or not assembly:
            raise ValueError('Elk item vereist "id", type "buis"/"plank", "pickup" en "assembly".')
        if item_id in layout:
            raise ValueError(f'Dubbel onderdeel-ID: {item_id}.')
        if pickup not in pickup_positions:
            raise ValueError(f'Pickup-positie bestaat niet: {pickup}.')
        if assembly not in assembly_positions:
            raise ValueError(f'Assembly-positie bestaat niet: {assembly}.')
        if pickup in used_pickup or assembly in used_assembly:
            raise ValueError('Elke pickup- en assembly-positie mag maar één keer aan een item gekoppeld zijn.')

        component = "PVC-buis" if kind == "buis" else "plank"
        layout[item_id] = {
            "component": component,
            "pickup": pickup,
            "assembly": assembly,
        }
        used_pickup.add(pickup)
        used_assembly.add(assembly)

    payload = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "items": layout,
    }
    ITEM_LAYOUT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def load_item_layout() -> dict[str, dict]:
    if not ITEM_LAYOUT_FILE.exists():
        raise RuntimeError(
            f"Onderdeelindeling ontbreekt: {ITEM_LAYOUT_FILE}. "
            "Voer eerst een calibration-taak met items uit."
        )
    return json.loads(ITEM_LAYOUT_FILE.read_text(encoding="utf-8"))["items"]


def selected_item_from_task(task: dict) -> tuple[str, dict]:
    """Lees buis/plank-ID uit human.json en haal de gekalibreerde indeling op."""
    has_pipe, has_board = "buis" in task, "plank" in task
    if has_pipe == has_board:
        raise ValueError('Geef precies één van "buis" of "plank" op.')
    item_id = str(task["buis"] if has_pipe else task["plank"]).strip()
    items = load_item_layout()
    if item_id not in items:
        raise ValueError(f"Onbekend onderdeel: {item_id}. Kies: {', '.join(items)}")
    item = items[item_id]
    requested_component = "PVC-buis" if has_pipe else "plank"
    if item["component"] != requested_component:
        raise ValueError(f"{item_id} is geen {requested_component}.")
    return item_id, item


def execute_vision_task(task: dict) -> dict:
    """Interface voor de algemene taakuitvoerder die human.json inleest.

    Bij een mislukte verificatie wordt RuntimeError opgegooid. De algemene
    robotcode moet dan stoppen en mag de volgende beweging niet uitvoeren.
    """
    task_name = task.get("task")

    # Kalibratie gebeurt expres per station: pickup en de volledige assembly
    # kunnen niet tegelijkertijd in hun correcte referentie-opstelling liggen.
    if task_name in {"calibrate_pickup", "calibrate_assembly"}:
        station_name = "pickup" if task_name == "calibrate_pickup" else "assembly"
        if type(task.get("new_calibration")) is not bool:
            raise ValueError('new_calibration moet true of false zijn.')
        if not task["new_calibration"]:
            return {
                "station": station_name,
                "gekalibreerd": False,
                "reden": "new_calibration is false; bestaande referentie blijft actief",
            }
        return calibrate_station(station_name)

    # Deze taak maakt geen foto. Hij bewaart alleen de vrije koppeling tussen
    # onderdeel-ID en de al gekalibreerde pickup-/assembly-posities.
    if task_name == "set_item_layout":
        return {"item_layout": save_item_layout(task.get("items", []))}

    # Oude gecombineerde taak blijft alleen bestaan voor oude JSON-bestanden.
    # Gebruik voortaan calibrate_pickup, calibrate_assembly en set_item_layout.
    if task_name == "calibration":
        raise ValueError(
            "Gebruik afzonderlijk calibrate_pickup, calibrate_assembly en set_item_layout."
        )

    if task_name == "vision_verify_pickup":
        item_id, item = selected_item_from_task(task)
        phase = str(task.get("phase", "available"))
        action_id = str(task.get("action_id", item_id))
        if phase == "available":
            result = request_transfer(action_id, item["component"], item["pickup"], item["assembly"])
            if not result["robot_mag_oppakken"]:
                raise RuntimeError(f"Vision blokkeert {item_id}: niet beschikbaar of assembly-doel niet vrij.")
            return result
        if phase == "picked":
            result = verify_pickup(action_id)
            if not result["robot_mag_naar_assembly"]:
                raise RuntimeError(f"Vision blokkeert {item_id}: niet goed opgepakt.")
            return result
        raise ValueError('phase moet "available" of "picked" zijn.')

    if task_name == "vision_verify_assembly":
        item_id, _ = selected_item_from_task(task)
        action_id = str(task.get("action_id", item_id))
        result = verify_assembly(action_id)
        if not result["robot_mag_door"]:
            raise RuntimeError(f"Vision blokkeert {item_id}: niet goed geplaatst op assembly.")
        return result

    if task_name == "vision_final_check":
        result = final_assembly_check()
        if not result["correct"]:
            raise RuntimeError("Vision: eindcontrole assembly is niet correct.")
        return result

    if task_name == "vision_cancel_transfer":
        return cancel_transfer(str(task["action_id"]), str(task.get("reason", "geannuleerd door taakuitvoerder")))

    raise ValueError(f"Onbekende vision-taak: {task_name}")


def final_assembly_check() -> dict:
    """Optionele eindcontrole nadat alle robotacties klaar zijn."""
    action_id = f"final_{time.strftime('%Y%m%d_%H%M%S')}"
    status, run_dir = run_single_station(ASSEMBLY, action_id, "final_check")
    result = {
        "station": "assembly",
        "correct": status["buizen_correct_geplaatst"] and status["planken_correct_geplaatst"],
        "status": status,
    }
    (run_dir / "final_check.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    # Handmatige test van dezelfde interface die Bas later aanroept.
    if TEST_ROBOT_REQUEST is not None:
        result = request_transfer(**TEST_ROBOT_REQUEST)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    if TEST_ROBOT_CONFIRM_ACTION_ID is not None:
        result = confirm_transfer(TEST_ROBOT_CONFIRM_ACTION_ID)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if not RUN_ASSEMBLY and not RUN_PICKUP:
        raise RuntimeError("Zet minimaal RUN_ASSEMBLY of RUN_PICKUP op True.")

    # Eén inspectiemap per Run houdt de resultaten bij elkaar en duidelijk.
    run_id = time.strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / f"inspection_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    combined = {
        "inspection_id": run_id,
        "assembly": None,
        "pickup": None,
    }
    if RUN_ASSEMBLY:
        combined["assembly"] = run_station(ASSEMBLY, run_dir)
    if RUN_PICKUP:
        combined["pickup"] = run_station(PICKUP, run_dir)

    # Slechts één JSON per Run, met de resultaten van beide stations.
    result_path = run_dir / "inspection_result.json"
    result_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(combined, ensure_ascii=False, indent=2))
    print(f"[info] Resultaten opgeslagen in: {run_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"[fout] {error}")
        sys.exit(1)
