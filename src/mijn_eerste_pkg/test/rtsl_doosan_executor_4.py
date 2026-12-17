#!/usr/bin/env python3
"""RTSL v0.1 interpreter for a Doosan arm on ROS 2 (dsr_controller2).

Safety/semantics in this revision:
- RTSL Cartesian poses are evaluated in the configured reference frame
  (RTSL_REFERENCE); the active constant is reported at start-up.
- move-ee mode=ptp solves and validates IK, then executes that exact joint
  solution with MoveJoint rather than asking the controller to solve IK again.
- move-ee mode=lin performs adaptive SLERP/linear-position branch preflight
  immediately before motion, from the robot's measured current joint state.
- Explicit LIN config is asserted at the measured start state and verified at
  the measured end state. Joint comparisons are 360-degree robust.
- LIN is refused unless the installed Doosan MoveLine implementation has been
  explicitly verified to use shortest-path SO(3)/SLERP-equivalent orientation
  interpolation. Set DOOSAN_MOVELINE_ORIENTATION_IS_SLERP only after verifying
  this against the controller documentation and the physical robot.
- NEW: RTSL `gripper` is implemented on flange (tool) digital output. Width and
  force are rejected with E_UNSUPPORTED unless the installed gripper really
  supports them (RTSL v0.1 forbids silent degradation). `close` success means
  the output was commanded and read back, never that an object was grasped.
- added vision

Supported JSON tasks:
  {"task":"set", "param":"velocity", "value":0.5}
  {"task":"ptp"|"move_joint", "value":[0,-30,60,0,60,0], "vel":0.5}
  {"task":"move-ee", "mode":"ptp",
   "pose":{"pos":[0.40,-0.10,0.25], "quat":[0.0,0.7071,0.7071,0.0]},
   "config":{"shoulder":"SR","elbow":"EU","wrist":"WN"}, "vel":0.25}
  {"task":"move-ee", "mode":"lin",
   "pose":{"pos":[0.40,-0.10,0.25], "quat":[0.0,0.7071,0.7071,0.0]},
   "config":{"shoulder":"SR","elbow":"EU","wrist":"WN"}, "vel":0.05}
  {"task":"gripper", "action":"open"|"close"}
  {"task":"check", "condition":"tube_in_region",
   "region":{"x":120,"y":80,"width":200,"height":120}}
  {"task":"wait", "value":2}

RTSL: metres, radians/seconds/SI in source language; quaternion order w,x,y,z.
Doosan posx: mm, mm, mm, ZYZ Euler degrees.
Vision region coordinates: image pixels, origin at the top-left, x points right,
y points down. Width and height describe the rectangle from (x, y).

Execution overview:
1. Read and validate the complete JSON program before sending any command.
2. Connect to the ROS services needed by any instruction in that program.
3. Execute instructions from top to bottom; the first error stops the program.

Dry run: RTSL_DRY_RUN=1 disables robot and gripper outputs while retaining
program parsing and Cartesian IK/FK preflight. It does not skip a vision check.

{
    "task": "check",
    "condition": "tube_in_region",
    "region": {"x": 100, "y": 100, "width": 300, "height": 200},
    "comment": "Vision team: replace this example ROI with the tube search area in camera pixels."
  },
"""

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
import sys

VISION_MODULE_DIR = Path(
    "/home/bbrug1/ROS2V2_ws/src/mijn_eerste_pkg/test/vision_test"
)

if str(VISION_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_MODULE_DIR))

try:
    from pvc_bbox_reference_inspection import execute_vision_task
except ImportError as error:
    raise SystemExit(
        f"Visionmodule kon niet worden geladen uit {VISION_MODULE_DIR}: {error}"
    )

import rclpy
from dsr_msgs2.srv import GetCurrentPosj, Ikin, MoveJoint, MoveLine

try:
    from dsr_msgs2.srv import Fkin
    HAVE_FKIN = True
except ImportError:
    Fkin = None
    HAVE_FKIN = False

try:
    from dsr_msgs2.srv import SetToolDigitalOutput
    HAVE_TOOL_DO = True
except ImportError:
    SetToolDigitalOutput = None
    HAVE_TOOL_DO = False

try:
    from dsr_msgs2.srv import GetToolDigitalOutput
    HAVE_TOOL_DO_READBACK = True
except ImportError:
    GetToolDigitalOutput = None
    HAVE_TOOL_DO_READBACK = False

# ------------------- configuration-override helpers -------------------
# Settings below may be overridden by environment variables so the gripper
# port can be changed without editing this file. A malformed override is a
# hard failure at import time: silently falling back to the default could
# actuate the wrong flange output.
CONFIG_SOURCES = {}


def _env_raw(name, default):
    """Read an environment override and record whether it was supplied."""
    value = os.environ.get(name)
    CONFIG_SOURCES[name] = "env" if value is not None else "default"
    return default if value is None else value.strip()


def _env_int(name, default):
    """Read an integer environment override or stop on invalid input."""
    value = _env_raw(name, default)
    if value is default:
        return default
    try:
        return int(value, 10)
    except ValueError:
        raise SystemExit(f"{name}={value!r} is not an integer.")


def _env_float(name, default):
    """Read a finite floating-point environment override."""
    value = _env_raw(name, default)
    if value is default:
        return default
    try:
        parsed = float(value)
    except ValueError:
        raise SystemExit(f"{name}={value!r} is not a number.")
    if not math.isfinite(parsed):
        raise SystemExit(f"{name}={value!r} must be finite.")
    return parsed


def _env_bool(name, default):
    """Read a boolean environment override using common true/false spellings."""
    value = _env_raw(name, default)
    if value is default:
        return default
    lowered = value.lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise SystemExit(f"{name}={value!r} is not a boolean.")


def _env_choice(name, default, allowed):
    """Read an environment value and require it to match an allowed option."""
    value = _env_raw(name, default)
    if value not in allowed:
        raise SystemExit(f"{name}={value!r} must be one of {sorted(allowed)}.")
    return value


# =========================== USER SETTINGS ============================
ROBOT_ID = "dsr01"
INSTRUCTION_FILE = Path("/home/bbrug1/ROS2V2_ws/src/mijn_eerste_pkg/test/Human.json")

# Set RTSL_DRY_RUN=1 to parse the full program and perform Cartesian IK/FK
# feasibility checks without sending motion or gripper output commands.
DRY_RUN = _env_bool("RTSL_DRY_RUN", False)
ENABLE_MOTION = not DRY_RUN

ROBOT_MODEL = "a0509"
CONTROLLER_VERSION = "DRCF GF02100100 / DRFL GL013304"

# RTSL specifies all Cartesian poses in the fixed world frame.  Doosan's
# standard reference constants are DR_BASE=0, DR_TOOL=1, DR_WORLD=2.
# NOTE: this is currently 0 (DR_BASE), which is only RTSL-correct if the RTSL
# world frame coincides exactly with the robot base frame. The active value and
# its name are reported at start-up so the discrepancy cannot stay silent.
RTSL_REFERENCE = 0  # 0 = DR_BASE, 2 = DR_WORLD
RTSL_REFERENCE_NAMES = {0: "DR_BASE", 1: "DR_TOOL", 2: "DR_WORLD"}

# Do not enable this until MoveLine's orientation interpolation has been
# confirmed for this exact controller/firmware and tested on the physical cell.
# If it is false, LIN is rejected rather than falsely claiming RTSL SLERP.
DOOSAN_MOVELINE_ORIENTATION_IS_SLERP = True

BACKEND_INITIAL_VELOCITY = 0.01
BACKEND_INITIAL_ACCELERATION = 0.01
BACKEND_INITIAL_MAX_VELOCITY = 1.0
BACKEND_INITIAL_MAX_ACCELERATION = 1.0

# PTP backend maxima: fraction 1.0 maps to these values. Verify on controller.
DOOSAN_PTP_MAX_VELOCITY_DEG_S = 150.0
DOOSAN_PTP_MAX_ACCELERATION_DEG_S2 = 150.0

# LIN caps in RTSL SI units. Verify against the cell safety envelope.
BACKEND_LIN_MAX_VELOCITY_M_S = 0.25
BACKEND_LIN_MAX_ACCELERATION_M_S2 = 1.0

# Rotational companions for Doosan MoveLine [mm/s, deg/s] and
# [mm/s^2, deg/s^2]. RTSL v0.1 has no separate rotational fields.
LIN_DEFAULT_ROT_VEL_DEG_S = 30.0
LIN_DEFAULT_ROT_ACC_DEG_S2 = 60.0

# ----------------------- Gripper back-end configuration ---------------
# The gripper is wired to the flange (tool) digital outputs of the Doosan
# controller. Verify the wiring, the port numbers, and the active level on the
# physical cell before enabling: a wrong level opens the gripper on `close`.
# `do_single` uses one configured output: the close level means closed and the
# opposite level means open. `do_pair` de-energises one coil before energising
# the other, so both directions are never commanded at the same time.
#
# >>> THIS IS WHERE YOU SET THE GRIPPER PORT. <<<
# Every value in this block can also be overridden with an environment
# variable, so you can change the port without editing this file:
#
#   RTSL_GRIPPER_CONTROL=do_single \
#   RTSL_GRIPPER_PORT=3 \
#   RTSL_GRIPPER_CLOSE_LEVEL=1 \
#   ros2 run mijn_eerste_pkg rtsl_doosan_executor.py
#
# The active values are printed in the "gripper_backend" line at start-up,
# together with where each one came from, so a stale shell variable cannot
# silently drive the wrong port.
GRIPPER_ENABLED = _env_bool("RTSL_GRIPPER_ENABLED", True)

# "do_single" : ONE output, its level selects open/closed (single-solenoid
#               valve, or a gripper with a single "close" input). This is the
#               one-port setup: port ON = closed, port OFF = open (by default).
# "do_pair"   : TWO outputs, one per direction (double-solenoid valve).
GRIPPER_CONTROL = _env_choice("RTSL_GRIPPER_CONTROL", "do_single",
                              {"do_single", "do_pair"})

# --- one-port mode (GRIPPER_CONTROL == "do_single") -------------------
GRIPPER_SINGLE_PORT = _env_int("RTSL_GRIPPER_PORT", 3)        # flange DO 1..6
GRIPPER_SINGLE_CLOSE_LEVEL = _env_int("RTSL_GRIPPER_CLOSE_LEVEL", 1)  # 0 or 1

# --- two-port mode (GRIPPER_CONTROL == "do_pair") ---------------------
GRIPPER_OPEN_PORT = _env_int("RTSL_GRIPPER_OPEN_PORT", 1)     # flange DO 1..6
GRIPPER_CLOSE_PORT = _env_int("RTSL_GRIPPER_CLOSE_PORT", 2)   # flange DO 1..6

# Doosan documents SetToolDigitalOutput as 0 = OFF, 1 = ON (the control-box
# service is documented with the inverse convention on some firmware). Keep
# these explicit and verify them with a multimeter / the teach pendant.
# Set RTSL_GRIPPER_LEVEL_ON=0 if your valve/gripper is active-low.
GRIPPER_LEVEL_ON = _env_int("RTSL_GRIPPER_LEVEL_ON", 1)
GRIPPER_LEVEL_OFF = 1 - GRIPPER_LEVEL_ON

# Flange DO ports are 1..6 on Doosan controllers.
TOOL_DO_PORT_RANGE = (1, 6)

# The RTSL `gripper` grammar allows width(w) [m] and force(f) [N]. A plain
# digital-output gripper has neither; RTSL v0.1 mandates rejection rather than
# silent degradation, so leave these False unless the hardware truly supports
# them (which also requires implementing the vendor-specific command below).
GRIPPER_SUPPORTS_WIDTH = False
GRIPPER_SUPPORTS_FORCE = False

# Open-loop actuation time: the digital output returns immediately, the jaws do
# not. This dwell is the only thing keeping the next motion line from starting
# mid-stroke. Measure it on the real gripper and add margin.
GRIPPER_ACTUATION_SETTLE_S = _env_float("RTSL_GRIPPER_SETTLE_S", 0.6)

# Read the output back after writing it. This verifies the command reached the
# controller; it does NOT verify jaw position or grasp (out of scope, v0.1).
GRIPPER_VERIFY_OUTPUT = _env_bool("RTSL_GRIPPER_VERIFY", True)

# Adaptive LIN preflight: every segment is no larger than either limit, with
# at least LIN_MIN_SEGMENTS. More samples cost more IK/FK service calls.
LIN_MIN_SEGMENTS = 20
LIN_MAX_SAMPLE_TRANSLATION_MM = 5.0
LIN_MAX_SAMPLE_ROTATION_DEG = 2.0
LIN_MAX_JOINT_JUMP_DEG = 15.0
LIN_BRANCH_MATCH_TOL_DEG = 2.0
LIN_MIN_POS_FOR_TRANSLATION_MM = 0.1

# Execution-state verification tolerances.
PTP_END_MATCH_TOL_DEG = 2.0

JOINT_LIMITS_DEG = [
    (-360.0, 360.0),
    (-360.0, 360.0),
    (-160.0, 160.0),
    (-360.0, 360.0),
    (-360.0, 360.0),
    (-360.0, 360.0),
]

# Mapping from RTSL posture labels to the integer expected by Ikin.sol_space.
# For example, SR/EU/WF means right shoulder + elbow up + wrist flipped = 7.
CANONICAL_CONFIG_TO_DOOSAN_SOL = {
    ("SL", "ED", "WN"): 0, ("SL", "ED", "WF"): 1,
    ("SL", "EU", "WN"): 2, ("SL", "EU", "WF"): 3,
    ("SR", "ED", "WN"): 4, ("SR", "ED", "WF"): 5,
    ("SR", "EU", "WN"): 6, ("SR", "EU", "WF"): 7,
}

FKIN_POSITION_TOL_MM = 0.5
FKIN_ORIENTATION_TOL_DEG = 0.5
LARGE_MOTION_WARN_DEG = 180.0

SERVICE_TIMEOUT = 10.0
POSITION_RESPONSE_TIMEOUT = 10.0
IK_RESPONSE_TIMEOUT = 10.0
IO_RESPONSE_TIMEOUT = 5.0
MOTION_TIMEOUT_MARGIN = 30.0
MOTION_TIMEOUT_MINIMUM = 30.0
# =======================================================================

CONTROLLER_NAMESPACE = f"/{ROBOT_ID}/dsr_controller2"
POSITION_SERVICE = f"{CONTROLLER_NAMESPACE}/aux_control/get_current_posj"
IKIN_SERVICE = f"{CONTROLLER_NAMESPACE}/motion/ikin"
FKIN_SERVICE = f"{CONTROLLER_NAMESPACE}/motion/fkin"
MOVE_JOINT_SERVICE = f"{CONTROLLER_NAMESPACE}/motion/move_joint"
MOVE_LINE_SERVICE = f"{CONTROLLER_NAMESPACE}/motion/move_line"
SET_TOOL_DO_SERVICE = f"{CONTROLLER_NAMESPACE}/io/set_tool_digital_output"
GET_TOOL_DO_SERVICE = f"{CONTROLLER_NAMESPACE}/io/get_tool_digital_output"


@dataclass
class ModalValues:
    velocity: float
    acceleration: float
    max_velocity: float
    max_acceleration: float


class InterpreterError(Exception):
    def __init__(self, line, code, message):
        """Store a user-facing error with its RTSL line number and code."""
        super().__init__(message)
        self.line = line
        self.code = code
        self.message = message


def emit(line, status, code=None, payload=None):
    """Write one machine-readable result for an RTSL instruction."""
    print(json.dumps({"line": line, "status": status,
                      "code": code, "payload": payload}), flush=True)


def note(event, **fields):
    """Write a machine-readable diagnostic event that is not a line result."""
    print(json.dumps({"event": event, **fields}), flush=True)


# --------------------------------------------------------------------- #
# Scalar parsing and modal values
# --------------------------------------------------------------------- #
def _as_float(value, line, field):
    """Convert a JSON value to a finite float or report a parse error."""
    # bool is a subclass of int in Python; reject true/false instead of treating
    # them as numeric values such as 1.0 or 0.0 from a JSON instruction.
    if isinstance(value, bool):
        raise InterpreterError(line, "E_PARSE", f"{field} must be a number.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise InterpreterError(line, "E_PARSE", f"{field} must be a number.")
    if not math.isfinite(value):
        raise InterpreterError(line, "E_PARSE", f"{field} must be finite.")
    return value


def finite_positive(value, line, field):
    """Parse a finite number and require it to be greater than zero."""
    value = _as_float(value, line, field)
    if value <= 0:
        raise InterpreterError(line, "E_PARSE", f"{field} must be greater than zero.")
    return value


def finite_nonnegative(value, line, field):
    """Parse a finite number and allow zero but reject negative values."""
    value = _as_float(value, line, field)
    if value < 0:
        raise InterpreterError(line, "E_PARSE", f"{field} must not be negative.")
    return value


def initial_modal_values():
    """Validate backend defaults and create the initial RTSL speed settings."""
    values = ModalValues(
        finite_positive(BACKEND_INITIAL_VELOCITY, 0, "BACKEND_INITIAL_VELOCITY"),
        finite_positive(BACKEND_INITIAL_ACCELERATION, 0, "BACKEND_INITIAL_ACCELERATION"),
        finite_positive(BACKEND_INITIAL_MAX_VELOCITY, 0, "BACKEND_INITIAL_MAX_VELOCITY"),
        finite_positive(BACKEND_INITIAL_MAX_ACCELERATION, 0, "BACKEND_INITIAL_MAX_ACCELERATION"),
    )
    for name, value in (
        ("DOOSAN_PTP_MAX_VELOCITY_DEG_S", DOOSAN_PTP_MAX_VELOCITY_DEG_S),
        ("DOOSAN_PTP_MAX_ACCELERATION_DEG_S2", DOOSAN_PTP_MAX_ACCELERATION_DEG_S2),
        ("BACKEND_LIN_MAX_VELOCITY_M_S", BACKEND_LIN_MAX_VELOCITY_M_S),
        ("BACKEND_LIN_MAX_ACCELERATION_M_S2", BACKEND_LIN_MAX_ACCELERATION_M_S2),
        ("LIN_DEFAULT_ROT_VEL_DEG_S", LIN_DEFAULT_ROT_VEL_DEG_S),
        ("LIN_DEFAULT_ROT_ACC_DEG_S2", LIN_DEFAULT_ROT_ACC_DEG_S2),
    ):
        finite_positive(value, 0, name)
    if values.velocity > values.max_velocity or values.acceleration > values.max_acceleration:
        raise ValueError("Initial velocity/acceleration cannot exceed configured caps.")
    validate_gripper_configuration()
    return values


def validate_gripper_configuration():
    """Fail fast on an inconsistent gripper mapping, before any script runs."""
    if not GRIPPER_ENABLED:
        return
    if GRIPPER_CONTROL not in {"do_pair", "do_single"}:
        raise ValueError(f"GRIPPER_CONTROL must be 'do_pair' or 'do_single', "
                         f"not {GRIPPER_CONTROL!r}.")
    if GRIPPER_LEVEL_ON not in (0, 1):
        raise ValueError("RTSL_GRIPPER_LEVEL_ON / GRIPPER_LEVEL_ON must be 0 or 1.")
    if {GRIPPER_LEVEL_ON, GRIPPER_LEVEL_OFF} != {0, 1}:
        raise ValueError("GRIPPER_LEVEL_ON/OFF must be the two distinct values 0 and 1.")
    low, high = TOOL_DO_PORT_RANGE
    ports = ([GRIPPER_OPEN_PORT, GRIPPER_CLOSE_PORT] if GRIPPER_CONTROL == "do_pair"
             else [GRIPPER_SINGLE_PORT])
    for port in ports:
        if not isinstance(port, int) or isinstance(port, bool) or not low <= port <= high:
            raise ValueError(f"Gripper flange DO port {port!r} is outside {low}..{high}.")
    if GRIPPER_CONTROL == "do_pair" and GRIPPER_OPEN_PORT == GRIPPER_CLOSE_PORT:
        raise ValueError("GRIPPER_OPEN_PORT and GRIPPER_CLOSE_PORT must differ in do_pair mode.")
    if GRIPPER_CONTROL == "do_single" and GRIPPER_SINGLE_CLOSE_LEVEL not in (0, 1):
        raise ValueError("GRIPPER_SINGLE_CLOSE_LEVEL must be 0 or 1.")
    finite_nonnegative(GRIPPER_ACTUATION_SETTLE_S, 0, "GRIPPER_ACTUATION_SETTLE_S")
    if GRIPPER_SUPPORTS_WIDTH or GRIPPER_SUPPORTS_FORCE:
        raise ValueError("This back-end drives a digital-output gripper: width/force "
                         "cannot be honoured, so GRIPPER_SUPPORTS_* must stay False "
                         "until a vendor command for them is implemented.")


def gripper_output_plan(action):
    """Return [(port, level), ...] to write for 'open' or 'close'."""
    if GRIPPER_CONTROL == "do_pair":
        active, inactive = ((GRIPPER_CLOSE_PORT, GRIPPER_OPEN_PORT) if action == "close"
                            else (GRIPPER_OPEN_PORT, GRIPPER_CLOSE_PORT))
        # De-energise the opposite coil first: never drive both directions at once.
        return [(inactive, GRIPPER_LEVEL_OFF), (active, GRIPPER_LEVEL_ON)]
    level = (GRIPPER_SINGLE_CLOSE_LEVEL if action == "close"
             else 1 - GRIPPER_SINGLE_CLOSE_LEVEL)
    return [(GRIPPER_SINGLE_PORT, level)]


def report_initial_values(values):
    """Log the active robot, motion, frame, and gripper configuration."""
    note("initial_modal_values",
         robot_model=ROBOT_MODEL,
         controller_version=CONTROLLER_VERSION,
         rtsl_reference=RTSL_REFERENCE,
         rtsl_reference_name=RTSL_REFERENCE_NAMES.get(RTSL_REFERENCE, "UNKNOWN"),
         velocity=values.velocity,
         acceleration=values.acceleration,
         max_velocity=values.max_velocity,
         max_acceleration=values.max_acceleration,
         ptp_backend_max_velocity_deg_s=DOOSAN_PTP_MAX_VELOCITY_DEG_S,
         ptp_backend_max_acceleration_deg_s2=DOOSAN_PTP_MAX_ACCELERATION_DEG_S2,
         lin_backend_max_velocity_m_s=BACKEND_LIN_MAX_VELOCITY_M_S,
         lin_backend_max_acceleration_m_s2=BACKEND_LIN_MAX_ACCELERATION_M_S2,
         lin_default_rot_vel_deg_s=LIN_DEFAULT_ROT_VEL_DEG_S,
         lin_default_rot_acc_deg_s2=LIN_DEFAULT_ROT_ACC_DEG_S2,
         moveline_orientation_slerp_verified=DOOSAN_MOVELINE_ORIENTATION_IS_SLERP,
         quaternion_order="wxyz",
         fkin_validation=HAVE_FKIN,
         motion_enabled=ENABLE_MOTION,
         dry_run=DRY_RUN)
    overridden = sorted(name for name, source in CONFIG_SOURCES.items()
                        if source == "env" and name.startswith("RTSL_GRIPPER_"))
    note("gripper_backend",
         enabled=GRIPPER_ENABLED,
         control=GRIPPER_CONTROL,
         open_port=GRIPPER_OPEN_PORT if GRIPPER_CONTROL == "do_pair" else None,
         close_port=GRIPPER_CLOSE_PORT if GRIPPER_CONTROL == "do_pair" else None,
         single_port=GRIPPER_SINGLE_PORT if GRIPPER_CONTROL == "do_single" else None,
         single_close_level=(GRIPPER_SINGLE_CLOSE_LEVEL
                             if GRIPPER_CONTROL == "do_single" else None),
         level_on=GRIPPER_LEVEL_ON,
         level_off=GRIPPER_LEVEL_OFF,
         open_writes=gripper_output_plan("open") if GRIPPER_ENABLED else None,
         close_writes=gripper_output_plan("close") if GRIPPER_ENABLED else None,
         settle_s=GRIPPER_ACTUATION_SETTLE_S,
         verify_output=GRIPPER_VERIFY_OUTPUT and HAVE_TOOL_DO_READBACK,
         supports_width=GRIPPER_SUPPORTS_WIDTH,
         supports_force=GRIPPER_SUPPORTS_FORCE,
         set_tool_do_available=HAVE_TOOL_DO,
         env_overrides=overridden)
    if overridden:
        note("warning", detail=f"Gripper configuration overridden by environment "
                               f"variable(s): {overridden}. Confirm this is intended; "
                               "a stale shell variable drives the wrong flange output.")
    if RTSL_REFERENCE != 2:
        note("warning",
             detail=f"Cartesian poses are evaluated in "
                    f"{RTSL_REFERENCE_NAMES.get(RTSL_REFERENCE, RTSL_REFERENCE)}, not DR_WORLD. "
                    "This is only RTSL-correct if the RTSL world frame coincides with that frame.")
    if not HAVE_FKIN:
        note("warning", detail="Fkin unavailable: IK solutions are checked against "
                               "joint limits only; LIN cannot execute.")
    if not DOOSAN_MOVELINE_ORIENTATION_IS_SLERP:
        note("warning", detail="LIN is disabled until Doosan MoveLine orientation "
                               "interpolation is verified as SLERP-equivalent.")
    if GRIPPER_ENABLED and not HAVE_TOOL_DO:
        note("warning", detail="SetToolDigitalOutput is not in this dsr_msgs2 build: "
                               "gripper lines will be rejected with E_UNSUPPORTED.")
    if GRIPPER_ENABLED and GRIPPER_VERIFY_OUTPUT and not HAVE_TOOL_DO_READBACK:
        note("warning", detail="GetToolDigitalOutput unavailable: gripper output cannot "
                               "be read back, actuation stays open-loop.")
    if GRIPPER_ENABLED:
        note("warning", detail="gripper close reports success when the flange output was "
                               "commanded; grasp verification is out of scope in RTSL v0.1.")


def motion_value(instruction, line, short_name, long_name, default):
    """Read one per-motion speed field, rejecting duplicate aliases."""
    present = [name for name in (short_name, long_name) if name in instruction]
    if len(present) > 1:
        raise InterpreterError(line, "E_PARSE",
                               f"Use only one of {short_name} and {long_name}.")
    return finite_positive(instruction[present[0]], line, present[0]) if present else default


def validate_ptp(line, velocity, acceleration, modal):
    """Enforce PTP fraction limits and the active modal caps."""
    # PTP rates are dimensionless fractions in RTSL v0.1. The backend maps 1.0
    # to its configured maximum, so a larger value would exceed that contract.
    if velocity > 1.0 or velocity > modal.max_velocity:
        raise InterpreterError(line, "E_LIMIT",
                               "PTP velocity exceeds its cap or portable range 0-1.")
    if acceleration > 1.0 or acceleration > modal.max_acceleration:
        raise InterpreterError(line, "E_LIMIT",
                               "PTP acceleration exceeds its cap or portable range 0-1.")


def validate_lin(line, velocity, acceleration, modal):
    """Enforce LIN SI-unit limits and the configured backend caps."""
    # LIN rates are physical SI values, unlike PTP fractions. Check both the
    # program's modal caps and the configured limits for this Doosan backend.
    if velocity > modal.max_velocity:
        raise InterpreterError(line, "E_LIMIT", "LIN velocity exceeds modal max-velocity.")
    if acceleration > modal.max_acceleration:
        raise InterpreterError(line, "E_LIMIT", "LIN acceleration exceeds modal max-acceleration.")
    if velocity > BACKEND_LIN_MAX_VELOCITY_M_S:
        raise InterpreterError(line, "E_LIMIT",
                               f"LIN velocity {velocity} m/s exceeds back-end cap "
                               f"{BACKEND_LIN_MAX_VELOCITY_M_S} m/s.")
    if acceleration > BACKEND_LIN_MAX_ACCELERATION_M_S2:
        raise InterpreterError(line, "E_LIMIT",
                               f"LIN acceleration {acceleration} m/s^2 exceeds back-end cap "
                               f"{BACKEND_LIN_MAX_ACCELERATION_M_S2} m/s^2.")


def warn_modal_ambiguity(line, param, value):
    """Warn when one RTSL modal value has different PTP and LIN units."""
    if param not in {"velocity", "acceleration", "max-velocity", "max-acceleration"}:
        return
    kind = "velocity" if "velocity" in param else "acceleration"
    lin_unit = "m/s" if kind == "velocity" else "m/s^2"
    note("warning_modal_ambiguity", line=line, param=param, value=value,
         detail=f"RTSL v0.1 has one modal '{kind}' shared by ptp (fraction 0..1) "
                f"and lin ({lin_unit}). Prefer explicit per-line vel/acc overrides.")


# --------------------------------------------------------------------- #
# Joint and configuration helpers
# --------------------------------------------------------------------- #
def joint_delta_deg(a, b):
    """Shortest equivalent angular difference a-b, in [-180, 180)."""
    # -179 and +181 degrees describe the same pose; wrapping avoids counting
    # that pair as a 360-degree jump during branch and state comparisons.
    return (a - b + 180.0) % 360.0 - 180.0


def angular_distance(a, b):
    """Return the squared shortest-angle distance between joint vectors."""
    return sum(joint_delta_deg(x, y) ** 2 for x, y in zip(a, b))


def max_joint_jump_deg(a, b):
    """Return the largest shortest-angle change between corresponding joints."""
    return max(abs(joint_delta_deg(x, y)) for x, y in zip(a, b))


def joint_limit_violations(joints):
    """List joint values that are non-finite or outside configured limits."""
    out = []
    for index, (angle, (low, high)) in enumerate(zip(joints, JOINT_LIMITS_DEG), start=1):
        if not math.isfinite(angle) or not low <= angle <= high:
            out.append({"joint": index, "value": round(angle, 4), "limit": [low, high]})
    return out


def parse_joints(value, line):
    """Validate and parse a six-joint PTP target expressed in degrees."""
    # The controller expects six joint angles in degrees. Validate them before
    # they enter the execution plan, so malformed targets cannot reach ROS.
    if not isinstance(value, list) or len(value) != 6:
        raise InterpreterError(line, "E_PARSE",
                               "PTP value must be a six-element joint-angle list.")
    joints = [_as_float(angle, line, f"joint {index + 1}")
              for index, angle in enumerate(value)]
    violations = joint_limit_violations(joints)
    if violations:
        raise InterpreterError(line, "E_LIMIT",
                               f"Joint angles outside configured limits: {violations}")
    return joints


def parse_config(value, line):
    """Validate shoulder/elbow/wrist labels and map them to a Doosan sol."""
    # Keep JSON posture names readable, then translate them to the integer
    # sol_space accepted by Doosan's IK service.
    if not isinstance(value, dict) or set(value) != {"shoulder", "elbow", "wrist"}:
        raise InterpreterError(line, "E_PARSE",
                               "config needs shoulder, elbow, and wrist fields.")
    config = (value["shoulder"], value["elbow"], value["wrist"])
    if (config[0] not in {"SL", "SR"} or config[1] not in {"EU", "ED"}
            or config[2] not in {"WN", "WF"}):
        raise InterpreterError(line, "E_PARSE", "Invalid canonical IK configuration.")
    sol = CANONICAL_CONFIG_TO_DOOSAN_SOL.get(config)
    if sol is None:
        raise InterpreterError(line, "E_UNSUPPORTED",
                               "No validated Doosan sol mapping for this config.")
    return config, sol


def parse_gripper(instruction, line):
    """Validate a gripper instruction and determine the actual output write."""
    allowed = {"task", "action", "width", "force", "port", "close_level"}
    unknown = set(instruction) - allowed
    if unknown:
        raise InterpreterError(line, "E_PARSE",
                               f"Unknown gripper field(s): {sorted(unknown)}.")

    action = instruction.get("action")
    if action not in {"open", "close"}:
        raise InterpreterError(line, "E_PARSE",
                               "gripper requires action 'open' or 'close'.")
    if not GRIPPER_ENABLED:
        raise InterpreterError(line, "E_UNSUPPORTED",
                               "No gripper is configured on this back-end.")
    if ENABLE_MOTION and not HAVE_TOOL_DO:
        raise InterpreterError(line, "E_UNSUPPORTED",
                               "SetToolDigitalOutput is not available in dsr_msgs2.")

    if "width" in instruction:
        raise InterpreterError(line, "E_UNSUPPORTED",
                               "This digital-output gripper has no width control.")
    if "force" in instruction:
        raise InterpreterError(line, "E_UNSUPPORTED",
                               "This digital-output gripper has no force control.")

    json_configured = "port" in instruction or "close_level" in instruction
    if json_configured:
        if GRIPPER_CONTROL != "do_single":
            raise InterpreterError(line, "E_UNSUPPORTED",
                                   "JSON port/close_level currently requires do_single mode.")
        if "port" not in instruction or "close_level" not in instruction:
            raise InterpreterError(line, "E_PARSE",
                                   "Specify both port and close_level in JSON.")
        port = instruction["port"]
        close_level = instruction["close_level"]
        low, high = TOOL_DO_PORT_RANGE
        if type(port) is not int or not low <= port <= high:
            raise InterpreterError(line, "E_PARSE",
                                   f"port must be an integer from {low} to {high}.")
        if type(close_level) is not int or close_level not in (0, 1):
            raise InterpreterError(line, "E_PARSE",
                                   "close_level must be 0 or 1.")
        level = close_level if action == "close" else 1 - close_level
        outputs = [(port, level)]
    else:
        outputs = gripper_output_plan(action)

    return {"action": action, "outputs": outputs,
            "width": None, "force": None}


VISION_TASKS = {
    "calibrate_pickup",
    "calibrate_assembly",
    "wait_for_user",
    "set_item_layout",
    "vision_verify_pickup",
    "vision_verify_assembly",
    "vision_final_check",
}


def parse_vision_task(instruction, line):
    """Valideer een visiontaak uit Human.json."""
    task = instruction.get("task")
    
    if task == "wait_for_user":
        if set(instruction) != {"task", "after_calibration", "message"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                "wait_for_user vereist after_calibration en message.",
            )

        if instruction["after_calibration"] not in {"pickup", "assembly"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                'after_calibration moet "pickup" of "assembly" zijn.',
            )

        if not isinstance(instruction["message"], str):
            raise InterpreterError(
                line,
                "E_PARSE",
                "wait_for_user.message moet tekst zijn.",
            )

        return instruction

    if task in {"calibrate_pickup", "calibrate_assembly"}:
        if set(instruction) != {"task", "new_calibration"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                f"{task} vereist alleen new_calibration: true of false.",
            )

        if type(instruction["new_calibration"]) is not bool:
            raise InterpreterError(
                line,
                "E_PARSE",
                "new_calibration moet true of false zijn.",
            )

        return instruction

    if task == "set_item_layout":
        if set(instruction) != {"task", "items"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                "set_item_layout vereist alleen een items-lijst.",
            )

        if not isinstance(instruction["items"], list) or not instruction["items"]:
            raise InterpreterError(
                line,
                "E_PARSE",
                "set_item_layout.items moet een niet-lege lijst zijn.",
            )

        return instruction

    if task == "vision_verify_pickup":
        allowed = {"task", "buis", "plank", "phase", "action_id"}

        if not set(instruction) <= allowed:
            raise InterpreterError(
                line,
                "E_PARSE",
                "Ongeldige velden in vision_verify_pickup.",
            )

        has_pipe = "buis" in instruction
        has_board = "plank" in instruction

        if has_pipe == has_board:
            raise InterpreterError(
                line,
                "E_PARSE",
                "vision_verify_pickup vereist precies één van buis of plank.",
            )

        if instruction.get("phase") not in {"available", "picked"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                'vision_verify_pickup.phase moet "available" of "picked" zijn.',
            )

        return instruction

    if task == "vision_verify_assembly":
        allowed = {"task", "buis", "plank", "action_id"}

        if not set(instruction) <= allowed:
            raise InterpreterError(
                line,
                "E_PARSE",
                "Ongeldige velden in vision_verify_assembly.",
            )

        has_pipe = "buis" in instruction
        has_board = "plank" in instruction

        if has_pipe == has_board:
            raise InterpreterError(
                line,
                "E_PARSE",
                "vision_verify_assembly vereist precies één van buis of plank.",
            )

        return instruction

    if task == "vision_final_check":
        if set(instruction) != {"task"}:
            raise InterpreterError(
                line,
                "E_PARSE",
                "vision_final_check heeft geen extra velden.",
            )

        return instruction

    raise InterpreterError(line, "E_UNSUPPORTED", f"Onbekende visiontaak: {task}.")


# --------------------------------------------------------------------- #
# Orientation and pose conversion
# --------------------------------------------------------------------- #
def quaternion_to_matrix(w, x, y, z):
    """Convert a unit wxyz quaternion into a 3x3 rotation matrix."""
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)),
        (2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)),
    )


def matrix_to_zyz_degrees(r):
    """Convert a rotation matrix to Doosan's ZYZ Euler angles in degrees."""
    beta = math.acos(max(-1.0, min(1.0, r[2][2])))
    if abs(math.sin(beta)) > 1e-9:
        alpha = math.atan2(r[1][2], r[0][2])
        gamma = math.atan2(r[2][1], -r[2][0])
    elif r[2][2] > 0:
        alpha, gamma = math.atan2(r[1][0], r[0][0]), 0.0
    else:
        alpha, gamma = math.atan2(-r[0][1], -r[0][0]), 0.0
    return [math.degrees(alpha), math.degrees(beta), math.degrees(gamma)]


def zyz_degrees_to_matrix(a_deg, b_deg, c_deg):
    """Convert Doosan ZYZ Euler angles in degrees into a rotation matrix."""
    a, b, c = (math.radians(v) for v in (a_deg, b_deg, c_deg))
    ca, sa, cb, sb, cc, sc = (math.cos(a), math.sin(a), math.cos(b),
                              math.sin(b), math.cos(c), math.sin(c))
    return (
        (ca * cb * cc - sa * sc, -ca * cb * sc - sa * cc, ca * sb),
        (sa * cb * cc + ca * sc, -sa * cb * sc + ca * cc, sa * sb),
        (-sb * cc,                sb * sc,                cb),
    )


def rotation_angle_deg(ra, rb):
    """Measure the smallest angular difference between two rotations."""
    trace = sum(ra[i][0] * rb[i][0] + ra[i][1] * rb[i][1] + ra[i][2] * rb[i][2]
                for i in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, (trace - 1.0) / 2.0))))


def quaternion_normalise(quat, line):
    """Validate a near-unit wxyz quaternion and return its normalized form."""
    # A quaternion must be close to unit length to represent a rotation. Reject
    # badly scaled input rather than silently accepting an ambiguous pose.
    if not isinstance(quat, list) or len(quat) != 4:
        raise InterpreterError(line, "E_PARSE", "quat must be [w, x, y, z].")
    w, x, y, z = (_as_float(v, line, "quat") for v in quat)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    if abs(norm - 1.0) > 1e-3:
        raise InterpreterError(line, "E_PARSE",
                               "Quaternion norm deviates from 1 by more than 1e-3.")
    return [w / norm, x / norm, y / norm, z / norm]


def matrix_to_quaternion(r):
    """Convert a rotation matrix into a normalized wxyz quaternion."""
    """Return normalised (w, x, y, z), using Shepperd's stable method."""
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, x, y, z = (0.25 * s, (r[2][1] - r[1][2]) / s,
                      (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s)
    elif r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2
        w, x, y, z = ((r[2][1] - r[1][2]) / s, 0.25 * s,
                      (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s)
    elif r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2
        w, x, y, z = ((r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s,
                      0.25 * s, (r[1][2] + r[2][1]) / s)
    else:
        s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2
        w, x, y, z = ((r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s,
                      (r[1][2] + r[2][1]) / s, 0.25 * s)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    return [w / norm, x / norm, y / norm, z / norm]


def quaternion_slerp(q0, q1, t):
    """Interpolate between two unit quaternions along their shortest arc."""
    """Shortest-arc SLERP between unit wxyz quaternions."""
    # q and -q represent the same orientation. Flip q1 when needed so the
    # interpolation follows the shorter rotational path.
    dot = sum(a * b for a, b in zip(q0, q1))
    if dot < 0.0:
        q1 = [-v for v in q1]
        dot = -dot
    if dot > 0.9995:
        out = [a + t * (b - a) for a, b in zip(q0, q1)]
        norm = math.sqrt(sum(v * v for v in out))
        return [v / norm for v in out]
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * t
    s0 = math.sin(theta_0 - theta) / math.sin(theta_0)
    s1 = math.sin(theta) / math.sin(theta_0)
    return [s0 * a + s1 * b for a, b in zip(q0, q1)]


def parse_pose(value, line):
    """RTSL pose -> (position_mm, unit quaternion wxyz)."""
    if not isinstance(value, dict) or set(value) != {"pos", "quat"}:
        raise InterpreterError(line, "E_PARSE", "pose needs pos and quat fields.")
    if not isinstance(value["pos"], list) or len(value["pos"]) != 3:
        raise InterpreterError(line, "E_PARSE", "pose.pos must be [x, y, z] in metres.")
    # RTSL uses metres; Doosan posx services use millimetres.
    position_mm = [_as_float(c, line, "pose.pos") * 1000.0 for c in value["pos"]]
    return position_mm, quaternion_normalise(value["quat"], line)


def posx_from_pose(position_mm, quat_wxyz):
    """Convert position plus quaternion into Doosan mm/ZYZ pose format."""
    return list(position_mm) + matrix_to_zyz_degrees(quaternion_to_matrix(*quat_wxyz))


def self_test():
    """Run local math, mapping, and parser checks without connecting to ROS."""
    r = quaternion_to_matrix(0.0, 1.0, 0.0, 0.0)
    assert abs(r[0][0] - 1.0) < 1e-12 and abs(r[2][2] + 1.0) < 1e-12, r
    q = [0.0, 0.7071067811865476, 0.7071067811865476, 0.0]
    zyz = matrix_to_zyz_degrees(quaternion_to_matrix(*q))
    assert rotation_angle_deg(quaternion_to_matrix(*q), zyz_degrees_to_matrix(*zyz)) < 1e-6
    qh = quaternion_slerp([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], 0.5)
    expected = [math.cos(math.radians(45)), math.sin(math.radians(45)), 0.0, 0.0]
    assert max(abs(a - b) for a, b in zip(qh, expected)) < 1e-9, qh
    assert abs(joint_delta_deg(-179.0, 181.0)) < 1e-9
    assert sorted(CANONICAL_CONFIG_TO_DOOSAN_SOL.values()) == list(range(8))

    # Gripper mapping and parsing.
    validate_gripper_configuration()
    if GRIPPER_ENABLED:
        for action in ("open", "close"):
            plan = gripper_output_plan(action)
            ports = [port for port, _ in plan]
            assert len(ports) == len(set(ports)), plan
            low, high = TOOL_DO_PORT_RANGE
            assert all(low <= port <= high for port in ports), plan
            assert all(level in (0, 1) for _, level in plan), plan
        if GRIPPER_CONTROL == "do_pair":
            opening = dict(gripper_output_plan("open"))
            closing = dict(gripper_output_plan("close"))
            assert opening != closing
            # Exactly one coil energised per direction.
            assert list(opening.values()).count(GRIPPER_LEVEL_ON) == 1
            assert list(closing.values()).count(GRIPPER_LEVEL_ON) == 1
            # The de-energise write must precede the energise write.
            assert gripper_output_plan("close")[0][1] == GRIPPER_LEVEL_OFF
        else:
            # One-port mode: a single port, opposite levels for open and close.
            opening = gripper_output_plan("open")
            closing = gripper_output_plan("close")
            assert len(opening) == len(closing) == 1, (opening, closing)
            assert opening[0][0] == closing[0][0] == GRIPPER_SINGLE_PORT
            assert opening[0][1] != closing[0][1], (opening, closing)
            assert closing[0][1] == GRIPPER_SINGLE_CLOSE_LEVEL
        if HAVE_TOOL_DO:
            assert parse_gripper({"task": "gripper", "action": "close"}, 1)["action"] == "close"
            for bad in ({"task": "gripper"},
                        {"task": "gripper", "action": "shut"},
                        {"task": "gripper", "action": "open", "speed": 1}):
                try:
                    parse_gripper(bad, 1)
                except InterpreterError as error:
                    assert error.code == "E_PARSE", (bad, error.code)
                else:
                    raise AssertionError(f"gripper line should have been rejected: {bad}")
            if not GRIPPER_SUPPORTS_WIDTH:
                try:
                    parse_gripper({"task": "gripper", "action": "close", "width": 0.02}, 1)
                except InterpreterError as error:
                    assert error.code == "E_UNSUPPORTED", error.code
                else:
                    raise AssertionError("width must be rejected, not ignored.")


# --------------------------------------------------------------------- #
# Program parsing: no hardware calls and no IK resolution occur here.
# --------------------------------------------------------------------- #
def parse_program(instructions, initial):
    """Validate JSON instructions and return a plan without sending commands."""
    # Build a complete execution plan first. Parsing errors in a later JSON line
    # therefore stop the program before an earlier line can move the robot.
    # Modal settings are copied so parsing does not mutate the caller's defaults.
    if not isinstance(instructions, list):
        raise InterpreterError(0, "E_PARSE", "JSON root must be a list of instructions.")
    modal = ModalValues(**vars(initial))
    plan = []
    for line, instruction in enumerate(instructions, start=1):
        if not isinstance(instruction, dict) or not isinstance(instruction.get("task"), str):
            raise InterpreterError(line, "E_PARSE",
                                   "Each instruction needs an object with string task.")
        task = instruction["task"]
        if task == "set":
            if set(instruction) != {"task", "param", "value"} or instruction["param"] not in {
                "velocity", "acceleration", "max-velocity", "max-acceleration"
            }:
                raise InterpreterError(line, "E_PARSE", "Invalid set instruction.")
            param = instruction["param"]
            value = finite_positive(instruction["value"], line, "value")
            warn_modal_ambiguity(line, param, value)
            if param == "velocity":
                if value > modal.max_velocity:
                    raise InterpreterError(line, "E_LIMIT", "velocity exceeds max-velocity.")
                modal.velocity = value
            elif param == "acceleration":
                if value > modal.max_acceleration:
                    raise InterpreterError(line, "E_LIMIT", "acceleration exceeds max-acceleration.")
                modal.acceleration = value
            elif param == "max-velocity":
                if value < modal.velocity:
                    raise InterpreterError(line, "E_LIMIT",
                                           "max-velocity cannot be below active velocity.")
                modal.max_velocity = value
            else:
                if value < modal.acceleration:
                    raise InterpreterError(line, "E_LIMIT",
                                           "max-acceleration cannot be below active acceleration.")
                modal.max_acceleration = value
            plan.append((line, "set", {"param": param, "value": value}))
        elif task in {"ptp", "move_joint"}:
            allowed = {"task", "value", "vel", "velocity", "acc", "acceleration"}
            if not set(instruction) <= allowed or "value" not in instruction:
                raise InterpreterError(line, "E_PARSE", "Invalid PTP instruction.")
            velocity = motion_value(instruction, line, "vel", "velocity", modal.velocity)
            acceleration = motion_value(instruction, line, "acc", "acceleration", modal.acceleration)
            validate_ptp(line, velocity, acceleration, modal)
            plan.append((line, "ptp", (parse_joints(instruction["value"], line),
                                       velocity, acceleration)))
        elif task == "move-ee":
            allowed = {"task", "mode", "pose", "config", "vel", "velocity", "acc", "acceleration"}
            if (not set(instruction) <= allowed or instruction.get("mode") not in {"ptp", "lin"}
                    or "pose" not in instruction):
                raise InterpreterError(line, "E_PARSE", "Invalid move-ee instruction.")
            mode = instruction["mode"]
            velocity = motion_value(instruction, line, "vel", "velocity", modal.velocity)
            acceleration = motion_value(instruction, line, "acc", "acceleration", modal.acceleration)
            # A config is optional for PTP (the closest valid branch is chosen)
            # but, when supplied, it maps shoulder/elbow/wrist to one Doosan sol.
            requested_sol = parse_config(instruction["config"], line)[1] if "config" in instruction else None
            position_mm, quat_wxyz = parse_pose(instruction["pose"], line)
            if mode == "ptp":
                validate_ptp(line, velocity, acceleration, modal)
                plan.append((line, "move-ee-ptp",
                             (position_mm, quat_wxyz, requested_sol, velocity, acceleration)))
            else:
                validate_lin(line, velocity, acceleration, modal)
                plan.append((line, "move-ee-lin",
                             (position_mm, quat_wxyz, requested_sol, velocity, acceleration)))
        elif task in VISION_TASKS:
            plan.append((line, "vision", parse_vision_task(instruction, line)))
        elif task == "gripper":
            plan.append((line, "gripper", parse_gripper(instruction, line)))
        elif task == "check":
            plan.append((line, "check", parse_vision_check(instruction, line)))
        elif task == "wait":
            if set(instruction) != {"task", "value"}:
                raise InterpreterError(line, "E_PARSE", "Invalid wait instruction.")
            plan.append((line, "wait", finite_nonnegative(instruction["value"], line, "value")))
        elif task == "take-image":
            raise InterpreterError(line, "E_UNSUPPORTED",
                                   "This bare robot-controller back-end has no take-image support.")
        else:
            raise InterpreterError(line, "E_UNSUPPORTED", f"Unsupported task: {task}.")
    return plan


# --------------------------------------------------------------------- #
# ROS service plumbing
# --------------------------------------------------------------------- #
def vision_check_tube_in_region(node, region, line):
    """Vision-team integration hook. Return True/False for a completed check.

    IMPLEMENT THIS FUNCTION when the camera/inference interface is agreed:
      1. Request a fresh camera frame and a fresh tube inference from the
         vision node (do not reuse a stale result from an earlier frame).
      2. Pass the JSON region through unchanged; it is x/y/width/height in
         pixels, with origin top-left, x right and y down.
      3. Check the region against the received image dimensions.
      4. Return True only when the model detects a tube inside that region;
         return False for a valid inference with no tube.
      5. Raise RuntimeError (or let the ROS exception propagate) when the
         camera/service/model is unavailable. Do not report that as True.

    `node` is the executor's rclpy node, so the team can create a service
    client, subscription, or action client here (and can move client creation
    into main() later if the chosen interface should be initialized once).
    Until implemented, fail closed: a check must never silently pass.
    """
    raise InterpreterError(
        line, "E_UNSUPPORTED",
        "Vision check is not connected yet. Implement "
        "vision_check_tube_in_region() before running this program.")



def wait_for_service(client, service_name, required=True):
    """Wait for a ROS service or report a required/optional service failure."""
    print(f"Waiting for service: {service_name}", flush=True)
    if client.wait_for_service(timeout_sec=SERVICE_TIMEOUT):
        return True
    if required:
        raise RuntimeError(f"Service not found: {service_name}.")
    note("warning", detail=f"optional service unavailable: {service_name}")
    return False


def call_service(node, client, request, description, timeout):
    """Call a controller service with a timeout and require success=true."""
    # Controller services are synchronous from the interpreter's point of
    # view: do not advance until the response arrives or the timeout expires.
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        future.cancel()
        raise RuntimeError(f"Timed out while waiting for {description}.")
    response = future.result()
    if response is None or not getattr(response, "success", False):
        raise RuntimeError(f"Controller rejected or failed {description}.")
    return response


def try_call(node, client, request, timeout):
    """Try a ROS service call and return None instead of raising on failure."""
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
    if not future.done():
        future.cancel()
        return None
    response = future.result()
    if response is None or not getattr(response, "success", False):
        return None
    return response


def current_joints(node, position_client):
    """Fetch and validate the robot's current six joint angles in degrees."""
    response = call_service(node, position_client, GetCurrentPosj.Request(),
                            "the current joint-position response", POSITION_RESPONSE_TIMEOUT)
    joints = [float(angle) for angle in response.pos]
    if len(joints) != 6:
        raise RuntimeError(f"Controller returned {len(joints)} joints; expected six.")
    if not all(map(math.isfinite, joints)):
        raise RuntimeError("Controller returned a non-finite joint position.")
    return joints


def raw_ik(node, ik_client, pose, sol):
    """Request one Doosan IK solution-space result for a Cartesian pose."""
    # Forward the requested solution-space number without changing it. The
    # caller validates the returned joints and decides how to handle failure.
    request = Ikin.Request()
    request.pos = [float(v) for v in pose]
    request.sol_space = int(sol)
    request.ref = RTSL_REFERENCE
    response = try_call(node, ik_client, request, IK_RESPONSE_TIMEOUT)
    if response is None:
        return None
    joints = [float(angle) for angle in response.conv_posj]
    return joints if len(joints) == 6 and all(map(math.isfinite, joints)) else None


def raw_fk(node, fk_client, joints):
    """Request a Cartesian pose from FK for the supplied joint angles."""
    # FK is used to validate an IK result and to measure the current TCP pose
    # before calculating a Cartesian LIN path.
    request = Fkin.Request()
    request.pos = [float(angle) for angle in joints]
    request.ref = RTSL_REFERENCE
    response = try_call(node, fk_client, request, IK_RESPONSE_TIMEOUT)
    if response is None:
        return None
    pose = [float(v) for v in response.conv_posx]
    return pose if len(pose) == 6 and all(map(math.isfinite, pose)) else None


def ik_solution(node, ik_client, fk_client, pose, sol):
    """Return a validated IK joint vector or a reason why it was rejected."""
    # A successful IK response alone is insufficient: the joints must respect
    # configured limits and FK must reproduce the requested pose within tol.
    joints = raw_ik(node, ik_client, pose, sol)
    if joints is None:
        return None, "ikin reported failure"
    violations = joint_limit_violations(joints)
    if violations:
        return None, f"joint limits violated: {violations}"
    posx = raw_fk(node, fk_client, joints)
    if posx is None:
        return None, "fkin round-trip failed"
    dp = math.sqrt(sum((a - b) ** 2 for a, b in zip(posx[:3], pose[:3])))
    drot = rotation_angle_deg(zyz_degrees_to_matrix(*posx[3:]),
                              zyz_degrees_to_matrix(*pose[3:]))
    if dp > FKIN_POSITION_TOL_MM or drot > FKIN_ORIENTATION_TOL_DEG:
        return None, f"fkin round-trip off by {dp:.3f} mm / {drot:.3f} deg"
    return joints, None


# --------------------------------------------------------------------- #
# Gripper I/O
# --------------------------------------------------------------------- #
def write_tool_digital_output(node, set_do_client, index, value):
    """Set one flange digital output and require controller acknowledgement."""
    request = SetToolDigitalOutput.Request()
    request.index = int(index)
    request.value = int(value)
    call_service(node, set_do_client, request,
                 f"SetToolDigitalOutput(index={index}, value={value})",
                 IO_RESPONSE_TIMEOUT)


def read_tool_digital_output(node, get_do_client, index):
    """Read one flange digital output, returning None when readback fails."""
    if get_do_client is None:
        return None
    request = GetToolDigitalOutput.Request()
    request.index = int(index)
    response = try_call(node, get_do_client, request, IO_RESPONSE_TIMEOUT)
    return None if response is None else int(response.value)


def actuate_gripper(node, set_do_client, get_do_client, payload, line):
    """Drive the flange outputs for one RTSL gripper line and verify them."""
    # The readback confirms the controller's digital signal, not jaw position
    # or a successful grasp; the RTSL v0.1 interface has no grasp sensor.
    written = []
    for index, value in payload["outputs"]:
        write_tool_digital_output(node, set_do_client, index, value)
        written.append({"port": index, "value": value})

    if GRIPPER_ACTUATION_SETTLE_S > 0:
        time.sleep(GRIPPER_ACTUATION_SETTLE_S)

    readback = None
    if GRIPPER_VERIFY_OUTPUT and get_do_client is not None:
        readback = []
        for index, value in payload["outputs"]:
            actual = read_tool_digital_output(node, get_do_client, index)
            if actual is None:
                note("warning", line=line,
                     detail=f"GetToolDigitalOutput(index={index}) failed; gripper state "
                            "stays unverified.")
            elif actual != value:
                raise InterpreterError(
                    line, "E_DEVICE",
                    f"Flange DO port {index} reads {actual} after commanding {value}; "
                    "the gripper output did not take effect.")
            readback.append({"port": index, "value": actual})
    return written, readback


# --------------------------------------------------------------------- #
# IK resolution and LIN branch preflight
# --------------------------------------------------------------------- #
def select_ptp_solution(node, ik_client, fk_client, current, target_posx, requested_sol, line):
    """Choose the closest valid IK branch, or require the requested sol."""
    # Probe every Doosan solution space and keep only solutions that satisfy
    # joint limits and an FK round-trip to the requested Cartesian pose.
    # If the user selected a sol, never silently substitute another branch.
    candidates, rejected = {}, {}
    for sol in range(8):
        joints, reason = ik_solution(node, ik_client, fk_client, target_posx, sol)
        if joints is None:
            rejected[sol] = reason
        else:
            candidates[sol] = joints

    note("ik_candidates", line=line,
         doosan_pose_mm_zyz_deg=[round(v, 4) for v in target_posx],
         requested_sol=requested_sol,
         valid_solutions=sorted(candidates), rejected=rejected)
    if not candidates:
        raise InterpreterError(line, "E_UNREACHABLE", "Target pose has no valid IK solution.")
    if requested_sol is None:
        sol = min(candidates, key=lambda candidate: angular_distance(current, candidates[candidate]))
    elif requested_sol in candidates:
        sol = requested_sol
    else:
        raise InterpreterError(line, "E_UNREACHABLE_CONFIG",
                               f"Requested IK branch sol={requested_sol} is invalid at target "
                               f"({rejected.get(requested_sol, 'unknown reason')}).")
    return sol, candidates[sol]


def interpolate_posx(start_pos_mm, start_quat, end_pos_mm, end_quat, t):
    """Interpolate a straight position segment and quaternion SLERP sample."""
    pos = [a + t * (b - a) for a, b in zip(start_pos_mm, end_pos_mm)]
    quat = quaternion_slerp(start_quat, end_quat, t)
    return posx_from_pose(pos, quat)


def determine_start_sol(node, ik_client, fk_client, start_joints, start_posx):
    """Find the validated native sol that matches the measured current joints."""
    best_sol, best_joints, best_error = None, None, float("inf")
    for sol in range(8):
        joints, reason = ik_solution(node, ik_client, fk_client, start_posx, sol)
        if joints is None:
            continue
        error = angular_distance(joints, start_joints)
        if error < best_error:
            best_sol, best_joints, best_error = sol, joints, error
    if best_sol is None:
        return None, "no valid sol reproduces current pose"
    mismatch = max_joint_jump_deg(best_joints, start_joints)
    if mismatch > LIN_BRANCH_MATCH_TOL_DEG:
        return None, (f"closest sol={best_sol} differs from measured joints by "
                      f"{mismatch:.2f} deg")
    return best_sol, None


def assert_start_branch(node, ik_client, fk_client, start_joints, start_posx, sol, line):
    """Ensure an explicitly requested LIN branch is the measured start branch."""
    branch_joints, reason = ik_solution(node, ik_client, fk_client, start_posx, sol)
    if branch_joints is None:
        raise InterpreterError(line, "E_CONFIG_CHANGE",
                               f"LIN start pose is not valid on asserted sol={sol}: {reason}.")
    mismatch = max_joint_jump_deg(branch_joints, start_joints)
    if mismatch > LIN_BRANCH_MATCH_TOL_DEG:
        raise InterpreterError(line, "E_CONFIG_CHANGE",
                               f"LIN starts on a different branch than asserted sol={sol}; "
                               f"joint difference is {mismatch:.2f} deg.")


def lin_segment_count(start_pos_mm, start_quat, end_pos_mm, end_quat):
    """Choose LIN preflight sample count from distance and rotation limits."""
    distance_mm = math.sqrt(sum((a - b) ** 2 for a, b in zip(start_pos_mm, end_pos_mm)))
    rotation_deg = rotation_angle_deg(quaternion_to_matrix(*start_quat),
                                      quaternion_to_matrix(*end_quat))
    by_translation = math.ceil(distance_mm / LIN_MAX_SAMPLE_TRANSLATION_MM)
    by_rotation = math.ceil(rotation_deg / LIN_MAX_SAMPLE_ROTATION_DEG)
    return max(LIN_MIN_SEGMENTS, by_translation, by_rotation), distance_mm, rotation_deg


def preflight_lin(node, ik_client, fk_client, start_joints, start_posx, start_quat,
                  end_pos_mm, end_quat, sol, line):
    """Validate every adaptive SLERP/straight-line sample on one fixed branch."""
    # A single valid endpoint is not enough for LIN: an intermediate sample
    # could be unreachable or jump to another IK branch. Check the whole path.
    segments, distance_mm, rotation_deg = lin_segment_count(
        start_posx[:3], start_quat, end_pos_mm, end_quat)
    previous_joints = start_joints
    maximum_jump = 0.0

    for index in range(1, segments + 1):
        t = index / segments
        sample_pose = interpolate_posx(start_posx[:3], start_quat, end_pos_mm, end_quat, t)
        joints, reason = ik_solution(node, ik_client, fk_client, sample_pose, sol)
        if joints is None:
            raise InterpreterError(
                line, "E_CONFIG_CHANGE",
                f"LIN preflight sample {index}/{segments} (t={t:.4f}) rejected on "
                f"sol={sol}: {reason}. The asserted branch does not cover the path.")
        jump = max_joint_jump_deg(joints, previous_joints)
        if jump > LIN_MAX_JOINT_JUMP_DEG:
            raise InterpreterError(
                line, "E_CONFIG_CHANGE",
                f"LIN preflight joint jump {jump:.2f} deg between samples {index - 1} "
                f"and {index} exceeds {LIN_MAX_JOINT_JUMP_DEG} deg on sol={sol}.")
        maximum_jump = max(maximum_jump, jump)
        previous_joints = joints

    note("lin_preflight_ok", line=line, sol=sol,
         distance_mm=round(distance_mm, 3), rotation_deg=round(rotation_deg, 3),
         segments=segments, max_jump_deg=round(maximum_jump, 3))
    return previous_joints, distance_mm, rotation_deg, segments


# --------------------------------------------------------------------- #
# Motion execution
# --------------------------------------------------------------------- #
def ptp_timeout(start, target, velocity):
    """Estimate a bounded service timeout from largest joint travel and speed."""
    max_delta = max_joint_jump_deg(start, target)
    speed = max(velocity * DOOSAN_PTP_MAX_VELOCITY_DEG_S, 1e-6)
    return max(MOTION_TIMEOUT_MINIMUM, max_delta / speed + MOTION_TIMEOUT_MARGIN)


def lin_timeout(distance_mm, rotation_deg, velocity_m_s):
    """Estimate a bounded MoveLine timeout from translation and rotation."""
    translation_time = distance_mm / max(velocity_m_s * 1000.0, 1e-6)
    rotation_time = rotation_deg / max(LIN_DEFAULT_ROT_VEL_DEG_S, 1e-6)
    return max(MOTION_TIMEOUT_MINIMUM,
               max(translation_time, rotation_time) + MOTION_TIMEOUT_MARGIN)


def issue_move_joint(node, move_client, target, velocity, acceleration, timeout):
    """Build and send one Doosan MoveJoint request for the validated target."""
    # RTSL PTP velocity/acceleration are fractions. Convert them to the
    # configured Doosan degree-per-second backend caps before sending the call.
    request = MoveJoint.Request()
    request.pos = [float(v) for v in target]
    request.vel = float(velocity * DOOSAN_PTP_MAX_VELOCITY_DEG_S)
    request.acc = float(acceleration * DOOSAN_PTP_MAX_ACCELERATION_DEG_S2)
    request.time = 0.0
    request.radius = 0.0
    request.mode = 0
    request.blend_type = 0
    request.sync_type = 0
    call_service(node, move_client, request, "the MoveJoint command", timeout)


def issue_move_line(node, move_line_client, end_posx, velocity, acceleration,
                    distance_mm, rotation_deg):
    """Build and send one Doosan MoveLine request for a preflighted endpoint."""
    # RTSL LIN translation values use metres; Doosan MoveLine expects mm/s and
    # mm/s^2. Rotation uses the configured Doosan defaults because RTSL v0.1
    # has no separate angular speed or acceleration fields.
    request = MoveLine.Request()
    request.pos = [float(v) for v in end_posx]
    request.vel = [float(velocity * 1000.0), float(LIN_DEFAULT_ROT_VEL_DEG_S)]
    request.acc = [float(acceleration * 1000.0), float(LIN_DEFAULT_ROT_ACC_DEG_S2)]
    request.time = 0.0
    request.radius = 0.0
    request.ref = RTSL_REFERENCE
    request.mode = 0
    request.blend_type = 0
    request.sync_type = 0
    call_service(node, move_line_client, request, "the MoveLine command",
                 lin_timeout(distance_mm, rotation_deg, velocity))


def execute_plan(node, position_client, ik_client, fk_client, move_client,
                 move_line_client, set_do_client, get_do_client, plan):
    """Execute instructions sequentially and stop on the first failure."""
    # This is the only function that executes the prepared plan. It is
    # deliberately sequential, and any instruction error returns immediately
    # so later motion or gripper commands cannot run after a failed check.
    calibration_ran = {"pickup": False,"assembly": False,}

    for line, task, payload in plan:
        try:
            if task == "set":
                emit(line, "ok", payload=payload)
                continue

            if task == "wait":
                if not DRY_RUN:
                    time.sleep(payload)
                emit(line, "ok", payload={"wait_s": payload, "dry_run": DRY_RUN})
                continue

            if task == "vision":
                task_name = payload["task"]

                # Wacht alleen wanneer direct daarvoor daadwerkelijk opnieuw
                # is gekalibreerd. Bij new_calibration=false gaat hij meteen door.
                if task_name == "wait_for_user":
                    station = payload["after_calibration"]

                    if not calibration_ran[station]:
                        emit(line, "ok", payload={
                            "task": "wait_for_user",
                            "station": station,
                            "skipped": True,
                            "reason": "new_calibration=false",
                        })
                        continue

                    input(
                        f"\n[ACTIE NODIG]\n{payload['message']}\n"
                        "Druk Enter als klaar..."
                    )

                    emit(line, "ok", payload={
                        "task": "wait_for_user",
                        "station": station,
                        "skipped": False,
                    })
                    continue

                try:
                    result = execute_vision_task(payload)
                except Exception as error:
                    raise InterpreterError(
                        line,
                        "E_VISION_FAILED",
                        str(error),
                    )

                if task_name == "calibrate_pickup":
                    calibration_ran["pickup"] = result.get("gekalibreerd", False)

                elif task_name == "calibrate_assembly":
                    calibration_ran["assembly"] = result.get("gekalibreerd", False)

                emit(line, "ok", payload=result)
                continue

            if task == "gripper":
                written, readback = ([], None)
                # Dry-run reports the planned output but must never call the
                # SetToolDigitalOutput service.
                if ENABLE_MOTION:
                    written, readback = actuate_gripper(node, set_do_client,
                                                        get_do_client, payload, line)
                emit(line, "ok", payload={
                    "action": payload["action"],
                    "control": GRIPPER_CONTROL,
                    "outputs_planned": [{"port": port, "value": value}
                                         for port, value in payload["outputs"]],
                    "outputs_commanded": written,
                    "outputs_readback": readback,
                    "settle_s": GRIPPER_ACTUATION_SETTLE_S,
                    "grasp_verified": False,
                    "actuated": ENABLE_MOTION,
                })
                continue

            if task == "check":
                # This is a gate in the instruction stream: False or a vision
                # error stops execution immediately, so later robot commands
                # cannot run when the required tube is absent or unverified.
                detected = vision_check_tube_in_region(
                    node, payload["region"], line)
                if type(detected) is not bool:
                    raise InterpreterError(
                        line, "E_DEVICE",
                        "Vision hook must return the boolean True or False.")
                if not detected:
                    raise InterpreterError(
                        line, "E_CHECK_FAILED",
                        "No tube was detected inside the configured image region.")
                emit(line, "ok", payload={
                    "condition": payload["condition"],
                    "region": payload["region"],
                    "detected": True,
                    "comment": payload["comment"],
                })
                continue

            if task == "ptp":
                target, velocity, acceleration = payload
                current = current_joints(node, position_client)
                # In dry-run we still read the robot state for an accurate
                # report, but skip the MoveJoint call and end-state check.
                if ENABLE_MOTION:
                    issue_move_joint(node, move_client, target, velocity, acceleration,
                                     ptp_timeout(current, target, velocity))
                    actual = current_joints(node, position_client)
                    mismatch = max_joint_jump_deg(actual, target)
                    if mismatch > PTP_END_MATCH_TOL_DEG:
                        raise InterpreterError(
                            line, "E_DEVICE",
                            f"PTP ended {mismatch:.2f} deg from commanded joint target.")
                emit(line, "ok", payload={"posj": [round(a, 4) for a in target],
                                          "motion": ENABLE_MOTION})
                continue

            if task == "move-ee-ptp":
                position_mm, quat_wxyz, requested_sol, velocity, acceleration = payload
                current = current_joints(node, position_client)
                target_posx = posx_from_pose(position_mm, quat_wxyz)
                sol, joints = select_ptp_solution(node, ik_client, fk_client, current,
                                                  target_posx, requested_sol, line)
                travel = max_joint_jump_deg(current, joints)
                if travel > LARGE_MOTION_WARN_DEG:
                    note("warning", line=line, max_joint_travel_deg=round(travel, 2),
                         detail="large joint travel to selected IK solution")
                if ENABLE_MOTION:
                    # IK/FK validation can take several seconds. Do not execute
                    # a target selected from a start state that has since moved.
                    now = current_joints(node, position_client)
                    start_change = max_joint_jump_deg(now, current)
                    if start_change > LIN_BRANCH_MATCH_TOL_DEG:
                        raise InterpreterError(
                            line, "E_DEVICE",
                            f"Robot moved {start_change:.2f} deg during Cartesian PTP IK; "
                            "re-evaluate the target from the current state.")
                    # Execute the exact joint solution validated above. A Cartesian
                    # controller command would solve IK again and might choose a
                    # different branch than the one the user requested.
                    issue_move_joint(node, move_client, joints, velocity, acceleration,
                                     ptp_timeout(now, joints, velocity))
                    actual = current_joints(node, position_client)
                    mismatch = max_joint_jump_deg(actual, joints)
                    if mismatch > PTP_END_MATCH_TOL_DEG:
                        raise InterpreterError(
                            line, "E_DEVICE",
                            f"move-ee ptp ended {mismatch:.2f} deg from validated sol={sol}.")
                emit(line, "ok", payload={"sol": sol, "mode": "ptp",
                                          "posx_mm_zyz_deg": [round(v, 4) for v in target_posx],
                                          "posj": [round(a, 4) for a in joints],
                                          "motion": ENABLE_MOTION})
                continue

            if task == "move-ee-lin":
                if not DOOSAN_MOVELINE_ORIENTATION_IS_SLERP:
                    raise InterpreterError(
                        line, "E_UNSUPPORTED",
                        "LIN requires verified SLERP-equivalent Doosan MoveLine orientation "
                        "interpolation; set DOOSAN_MOVELINE_ORIENTATION_IS_SLERP only after "
                        "controller/documentation and physical-cell verification.")

                end_pos_mm, end_quat, requested_sol, velocity, acceleration = payload
                # Resolve immediately before executing this line from measured state.
                start_joints = current_joints(node, position_client)
                start_posx = raw_fk(node, fk_client, start_joints)
                if start_posx is None:
                    raise InterpreterError(line, "E_DEVICE",
                                           "Fkin failed on current joints before LIN motion.")
                start_quat = matrix_to_quaternion(zyz_degrees_to_matrix(*start_posx[3:]))

                if requested_sol is None:
                    sol, reason = determine_start_sol(node, ik_client, fk_client,
                                                      start_joints, start_posx)
                    if sol is None:
                        raise InterpreterError(line, "E_UNREACHABLE_CONFIG",
                                               f"Cannot infer LIN start branch: {reason}.")
                    note("lin_sol_asserted_from_start", line=line, sol=sol)
                else:
                    sol = requested_sol
                    assert_start_branch(node, ik_client, fk_client, start_joints,
                                        start_posx, sol, line)

                end_joints, distance_mm, rotation_deg, segments = preflight_lin(
                    node, ik_client, fk_client, start_joints, start_posx, start_quat,
                    end_pos_mm, end_quat, sol, line)
                end_posx = posx_from_pose(end_pos_mm, end_quat)

                if distance_mm < LIN_MIN_POS_FOR_TRANSLATION_MM:
                    note("warning", line=line,
                         detail=f"LIN pure rotation ({distance_mm:.3f} mm): translational "
                                "speed is irrelevant; rotational back-end default is used.")

                if ENABLE_MOTION:
                    # Preflight uses many IK/FK calls; reject if the measured
                    # start state changed before sending the MoveLine command.
                    now = current_joints(node, position_client)
                    start_change = max_joint_jump_deg(now, start_joints)
                    if start_change > LIN_BRANCH_MATCH_TOL_DEG:
                        raise InterpreterError(
                            line, "E_DEVICE",
                            f"Robot moved {start_change:.2f} deg during LIN preflight; "
                            "no MoveLine command was sent.")
                    # MoveLine gets the Cartesian endpoint only after the
                    # controller-side LIN interpolation has passed preflight.
                    issue_move_line(node, move_line_client, end_posx, velocity, acceleration,
                                    distance_mm, rotation_deg)
                    # Detect a controller-side branch switch after physical execution.
                    actual = current_joints(node, position_client)
                    mismatch = max_joint_jump_deg(actual, end_joints)
                    if mismatch > LIN_BRANCH_MATCH_TOL_DEG:
                        raise InterpreterError(
                            line, "E_CONFIG_CHANGE",
                            f"LIN controller end state differs from preflight sol={sol} by "
                            f"{mismatch:.2f} deg; possible controller-side branch switch.")

                emit(line, "ok", payload={
                    "sol": sol,
                    "mode": "lin",
                    "posx_mm_zyz_deg": [round(v, 4) for v in end_posx],
                    "posj": [round(a, 4) for a in end_joints],
                    "distance_mm": round(distance_mm, 3),
                    "rotation_deg": round(rotation_deg, 3),
                    "preflight_segments": segments,
                    "motion": ENABLE_MOTION,
                })
                continue

            raise RuntimeError(f"Internal error: unknown planned task {task!r}.")

        except RuntimeError as error:
            emit(line, "error", "E_DEVICE", str(error))
            return 1
        except InterpreterError as error:
            emit(error.line, "error", error.code, error.message)
            return 1
    return 0


def main():
    """Load the instruction file, prepare ROS clients, then run its plan."""
    if os.environ.get("RTSL_SELF_TEST") == "1":
        # A self-test is a local logic check; exit before ROS init or service
        # discovery so this option can never command the robot.
        self_test()
        note("self_test_ok")
        return 0
    rclpy.init()
    node = rclpy.create_node("rtsl_doosan_executor")
    try:
        initial = initial_modal_values()
        report_initial_values(initial)
        with INSTRUCTION_FILE.open(encoding="utf-8") as file:
            plan = parse_program(json.load(file), initial)

        position_client = node.create_client(GetCurrentPosj, POSITION_SERVICE)
        ik_client = node.create_client(Ikin, IKIN_SERVICE)
        move_client = node.create_client(MoveJoint, MOVE_JOINT_SERVICE)
        move_line_client = node.create_client(MoveLine, MOVE_LINE_SERVICE)
        fk_client = node.create_client(Fkin, FKIN_SERVICE) if HAVE_FKIN else None
        set_do_client = (node.create_client(SetToolDigitalOutput, SET_TOOL_DO_SERVICE)
                         if HAVE_TOOL_DO else None)
        get_do_client = (node.create_client(GetToolDigitalOutput, GET_TOOL_DO_SERVICE)
                         if HAVE_TOOL_DO_READBACK else None)

        wait_for_service(position_client, POSITION_SERVICE)
        needs_cartesian = any(task in {"move-ee-ptp", "move-ee-lin"}
                              for _, task, _ in plan)
        needs_lin = any(task == "move-ee-lin" for _, task, _ in plan)
        needs_joint_motion = any(task in {"ptp", "move-ee-ptp"}
                                 for _, task, _ in plan)
        needs_gripper = any(task == "gripper" for _, task, _ in plan)

        # Wait for every required service before executing line 1. This avoids
        # discovering halfway through a program that a later task has no
        # controller service. Optional gripper readback is handled separately.

        if needs_cartesian:
            wait_for_service(ik_client, IKIN_SERVICE)
            if fk_client is None or not wait_for_service(fk_client, FKIN_SERVICE, required=False):
                raise RuntimeError("move-ee requires Fkin for IK round-trip validation.")
        if ENABLE_MOTION and needs_joint_motion:
            wait_for_service(move_client, MOVE_JOINT_SERVICE)
        if ENABLE_MOTION and needs_lin:
            wait_for_service(move_line_client, MOVE_LINE_SERVICE)
        if ENABLE_MOTION and needs_gripper:
            if set_do_client is None:
                raise RuntimeError("gripper requires the SetToolDigitalOutput service type.")
            wait_for_service(set_do_client, SET_TOOL_DO_SERVICE)
            if GRIPPER_VERIFY_OUTPUT:
                if get_do_client is None or not wait_for_service(
                        get_do_client, GET_TOOL_DO_SERVICE, required=False):
                    get_do_client = None
                    note("warning", detail="gripper output read-back disabled: "
                                           "GetToolDigitalOutput is unavailable.")

        return execute_plan(node, position_client, ik_client, fk_client, move_client,
                            move_line_client, set_do_client, get_do_client, plan)
    except InterpreterError as error:
        emit(error.line, "error", error.code, error.message)
        return 1
    except AssertionError as error:
        emit(0, "error", "E_DEVICE", f"self-test failed: {error}")
        return 1
    except (OSError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        emit(0, "error", "E_DEVICE", str(error))
        return 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
