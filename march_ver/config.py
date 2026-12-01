# =============================================================================
# config.py
# =============================================================================
# ONE place for every tunable value and every feature flag in the pipeline.
# To turn a stage on/off: flip its ENABLE_ flag to True / False.
# To tune a parameter:    change the value here — no other file needs editing.
# =============================================================================
import ast
import csv
import os
from pathlib import Path

import cv2
# -----------------------------------------------------------------------------
# VIDEO
# ----------------------------------------------------------------------------- 
# VIDEO_PATH may be a local file or a direct HTTP(S) URL to a stored video.
# HTTP(S) videos are downloaded to a temporary file before OpenCV opens them.
# Example: VIDEO_PATH = "https://your-server.example/videos/phone_clip.mp4"
VIDEO_PATH = "D:\\Coding++\\web_dev_and_projects\\folderAssets\\open_cv_assets\\workings\\20260408_22.mp4"
# Per-video overrides go in video_configs.csv as video_path,config_key,value.
# If VIDEO_PATH has no matching rows, the defaults below are used.

# -----------------------------------------------------------------------------
# FEATURE FLAGS
# Each flag independently enables / disables one pipeline stage.
# Start with all True, then turn flags off one by one to understand
# each stage's individual contribution to the final result.
# -----------------------------------------------------------------------------
ENABLE_ROI          = False   # crop frame to a sub-region before processing
ENABLE_CLAHE        = True    # CLAHE contrast boost before motion detection
ENABLE_TOPHAT       = True    # top-hat spatial filter  (key for tiny objects)
ENABLE_FRAME_DIFF   = True    # 3-frame temporal difference
ENABLE_BG_SUB       = True    # MOG2 background subtraction
ENABLE_MORPH_CLEAN  = True    # morphological denoising of combined mask
ENABLE_BLOB_FILTER  = True    # area / circularity / solidity blob filter
ENABLE_TRAJECTORY   = False   # DISABLED — focus on raw detection first
ENABLE_KALMAN       = 1 # Kalman tracking with IDs
ENABLE_TRAIL        = 1   # keep trail history for permanent arc detection
SHOW_TRACK_TRAILS   = True # show live trails; permanent projectile arcs remain visible
SHOW_EXTRAPOLATION  = False # hide the red predicted continuation
ENABLE_CLASSIFIER   = 0   # classification off for now
ENABLE_DEBUG_VIEW   = True    # show intermediate mask windows while running
TEMP_DISABLE_TRACKING = False  # not needed — use proper flags above

# All advanced tracking disabled for detection-only mode
ENABLE_VELOCITY_CHECK    = True
ENABLE_SHAPE_DESCRIPTORS = True
KALMAN_USE_GRAVITY       = True

# -----------------------------------------------------------------------------
# PERFORMANCE
# -----------------------------------------------------------------------------
# Full resolution is critical — the ball is extremely tiny (2–4 px).
# Downscaling would erase it entirely.
PROCESS_SCALE = 0.75

# Process every frame so we don't miss the ball between skips.
FRAME_SKIP = 2

# -----------------------------------------------------------------------------
# ROI  (preprocessing/roi.py)
# -----------------------------------------------------------------------------
ROI_PERCENT  = 1
ROI_ANCHOR_X = 0.5
ROI_ANCHOR_Y = 0.5

# -----------------------------------------------------------------------------
# CLAHE  (preprocessing/clahe_gray.py)
# -----------------------------------------------------------------------------
# Higher clip limit helps pull the dark ball out against bright sky.
# Larger tile grid (8×8) gives more localised enhancement across the
# sky-to-ground gradient, boosting the ball wherever it appears.
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID  = (8, 8)

# -----------------------------------------------------------------------------
# TOP-HAT FILTER  (motion/tophat.py)
# -----------------------------------------------------------------------------
# The ball is ~2–5 px at full res.  An 11×11 kernel is good — it
# suppresses anything bigger than 11 px (clouds, poles, buildings)
# while preserving the tiny ball.
# Lower threshold (12) so we don't lose the faint ball against bright sky.
TOPHAT_MODE        = "both"
TOPHAT_KERNEL_SIZE = (11, 11)
TOPHAT_THRESHOLD   = 12

# -----------------------------------------------------------------------------
# 3-FRAME DIFFERENCE  (motion/frame_diff.py)
# -----------------------------------------------------------------------------
# Gap = 2 skips slow cloud drift.  Gap = 3 if clouds are fast.
# Threshold raised to 25 — cloud edges create subtle brightness shifts
# that must be suppressed while keeping the sharp ball movement.
FRAME_DIFF_GAP       = 2
FRAME_DIFF_THRESHOLD = 25

# -----------------------------------------------------------------------------
# MOG2 BACKGROUND SUBTRACTION  (motion/bg_sub.py)
# -----------------------------------------------------------------------------
# High history (500) so MOG2 learns the slowly drifting clouds as background.
# High varThreshold (40) — clouds subtly shift brightness frame-to-frame;
# the ball moves much faster and creates a stronger pixel change.
MOG2_HISTORY        = 500
MOG2_VAR_THRESHOLD  = 40
MOG2_DETECT_SHADOWS = False

# -----------------------------------------------------------------------------
# MASK COMBINATION  (motion/mask_combine.py)
# -----------------------------------------------------------------------------
# "tophat_and_any" — requires the top-hat spatial filter to confirm
# the object is small AND at least one temporal motion mask agrees.
# This kills large cloud regions (which pass motion but fail top-hat)
# and random single-pixel noise (which passes top-hat but fails motion).
MASK_COMBINE_MODE = "tophat_and_any"

# -----------------------------------------------------------------------------
# MORPHOLOGICAL CLEANING  (motion/morph_clean.py)
# -----------------------------------------------------------------------------
# (2,2) removes isolated single-pixel salt noise without erasing the
# tiny 2–5 px ball.  (1,1) = no cleaning; (3,3) = may erase ball.
MORPH_KERNEL_SIZE = (2, 2)

# -----------------------------------------------------------------------------
# BLOB FILTER  (detection/blob_filter.py)
# -----------------------------------------------------------------------------
# Extremely tiny ball: as small as 2 px² at full res.
# Raise MIN_BLOB_AREA only if you see too many single-pixel noise dots.
MIN_BLOB_AREA    = 5
MAX_BLOB_AREA    = 1000

# High circularity — the ball is round; clouds, poles, tree edges are not.
MIN_CIRCULARITY  = 0.2

# Solidity — ball is convex; cloud edge fragments are concave.
MIN_SOLIDITY     = 0.5

# Tight aspect ratio — the ball is ~1:1.
MAX_ASPECT_RATIO = 5

# -----------------------------------------------------------------------------
# ISOLATION FILTER  (detection/isolation_filter.py)
# -----------------------------------------------------------------------------
# Rejects blobs that are clustered together — noise sources like leaves
# and grass produce many nearby blobs, while the ball is always alone.
ENABLE_ISOLATION_FILTER  = True

# Pixel radius within which two blobs are considered neighbours.
# Set this to roughly 3–5x the expected ball diameter in pixels.
# At 50m the ball is ~6–8px wide, so start at 30–40px.
# Raise if clustered noise still passes. Lower if the ball itself
# is being rejected (it should never have neighbours this close).
ISOLATION_RADIUS         = 150

# Minimum number of blobs in a neighbourhood to trigger rejection.
# 2 = reject any blob that has even one neighbour (very strict).
# 3 = reject only when 3 or more blobs are near each other (recommended).
# The ball will never have neighbours, so 2 is safe but start at 3.
ISOLATION_MIN_CLUSTER    = 5

# -----------------------------------------------------------------------------
# TRAJECTORY VALIDATION  (detection/trajectory_fit.py)
# -----------------------------------------------------------------------------
TRAJECTORY_MIN_POINTS   = 5
TRAJECTORY_MAX_RESIDUAL = 50.0

# Velocity profile analysis thresholds (inactive when ENABLE_VELOCITY_CHECK=False)
VELOCITY_DX_MAX_VARIANCE     = 100.0
VELOCITY_DY_MIN_R2           = 0.1
VELOCITY_MAX_DIRECTION_FLIPS = 1

# Trajectory shape descriptor thresholds (inactive when ENABLE_SHAPE_DESCRIPTORS=False)
TRAJECTORY_MAX_ARC_RATIO    = 2.5
TRAJECTORY_MAX_APEX_COUNT   = 5
TRAJECTORY_MAX_SPEED_JITTER = 90.0

# -----------------------------------------------------------------------------
# KALMAN TRACKER  (tracking/kalman_tracker.py)
# -----------------------------------------------------------------------------
KALMAN_MAX_DISTANCE = 80       # wider gate — ball moves fast across open sky
KALMAN_MAX_MISSING  = 6        # keep track alive longer through brief occlusions

# Physics-constrained Kalman settings (inactive when KALMAN_USE_GRAVITY=False)
KALMAN_GRAVITY_PIXELS_PER_FRAME2 = 0.5
KALMAN_MAX_INNOVATION = 30.0

# -----------------------------------------------------------------------------
# TRACK CLASSIFIER  (detection/track_classifier.py)
# -----------------------------------------------------------------------------
# All values kept for reference but classifier is DISABLED above.
CLASSIFIER_MIN_AGE             = 4
CLASSIFIER_MIN_DISPLACEMENT    = 20.0
CLASSIFIER_MIN_SPEED           = 5.0
CLASSIFIER_MAX_SPEED           = 100.0
CLASSIFIER_MIN_PATH_EFFICIENCY = 0.3
CLASSIFIER_MIN_SPATIAL_SPREAD  = 35.0
CLASSIFIER_MIN_DIRECTION_RATIO = 0.7
CLASSIFIER_SHOW_PENDING        = True
CLASSIFIER_SHOW_NOISE          = True

# -----------------------------------------------------------------------------
# TRAIL  (tracking/trail_store.py)
# -----------------------------------------------------------------------------
TRAIL_LENGTH = 60   # longer trail to see the full arc across the sky

# -----------------------------------------------------------------------------
# PROJECTILE ARC DETECTION
# -----------------------------------------------------------------------------
# Checks each track's trail for a big downward parabola (thrown ball).
# A flag fires when a track's observed trail:
#   1. Spans at least ARC_MIN_SPAN_RATIO of the frame width horizontally
#   2. Fits a downward-opening parabola (positive 'a' in image coords)
#   3. Has enough curvature relative to its horizontal span
#   4. Has a parabola fit residual below ARC_MAX_RESIDUAL
#   5. Has at least ARC_MIN_POINTS observed positions
ARC_MIN_SPAN_RATIO = 0.2     # 40% of frame width minimum horizontal coverage
ARC_MAX_RESIDUAL   = 15.0     # max mean pixel error for the parabola fit
ARC_MIN_POINTS     = 8        # minimum observed trail points before checking
ARC_MIN_SAG_RATIO  = 0.02     # minimum parabola sag as a fraction of horizontal span
# Extrapolated red path stops this many pixels above the bottom of frame.
# 0  => extend to very bottom edge
# 80 => stop 80 px above bottom
EXTRAPOLATION_STOP_FROM_BOTTOM_PX = 400
PROJECTILE_ARC_DISPLAY_SECONDS = 4.0  # green/red paths remain visible this long

# -----------------------------------------------------------------------------
# DEBUG DISPLAY
# -----------------------------------------------------------------------------
# Enable the key masks to see what's happening at each stage.
DEBUG_SHOW_TOPHAT      = True
DEBUG_SHOW_FRAME_DIFF  = False
DEBUG_SHOW_BG_SUB      = False
DEBUG_SHOW_COMBINED    = True
DEBUG_SHOW_CLEANED     = True
DEBUG_SHOW_CONTOURS        = False
DEBUG_SHOW_FILTER_AREA     = False
DEBUG_SHOW_FILTER_ASPECT   = False
DEBUG_SHOW_FILTER_CIRCULAR = False
DEBUG_SHOW_FILTER_SOLIDITY = False
DEBUG_SHOW_FINAL_DETECTION = False

DISPLAY_MAX_W = 1280
DISPLAY_MAX_H = 720

# Drawing colours (BGR)
COLOR_BBOX   = (0, 255, 0)    # green   bounding box
COLOR_ID     = (0, 0, 255)    # red     object ID label
COLOR_CENTER = (255, 0, 0)    # blue    centroid dot
COLOR_TRAIL  = (0, 255, 255)  # yellow  trajectory trail

FONT_FACE      = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.5
FONT_THICKNESS = 1


def _normalise_video_path(path: str) -> str:
    if "://" in path:
        return path.strip()
    return os.path.normcase(os.path.abspath(os.path.expanduser(path.strip())))


def _parse_config_value(key: str, raw: str, default):
    if isinstance(default, bool):
        value = raw.casefold()
        if value not in ("true", "false"):
            raise ValueError(f"{key} must be True or False, got {raw!r}")
        return value == "true"

    try:
        if isinstance(default, tuple):
            value = ast.literal_eval(raw)
            if (not isinstance(value, tuple)
                    or len(value) != len(default)
                    or any(type(item) is not type(expected)
                           for item, expected in zip(value, default))):
                raise ValueError(f"{key} must be a tuple matching {default!r}")
            return value
        if type(default) is int:
            try:
                return int(raw)
            except ValueError:
                integer_part, separator, fraction = raw.partition(".")
                if separator and fraction and not fraction.strip("0"):
                    return int(integer_part)
                raise
        if type(default) is float:
            return float(raw)
        if isinstance(default, str):
            return raw
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid value for {key}: {raw!r}") from exc

    raise TypeError(f"CSV overrides are unsupported for {key}")


def _load_video_overrides(video_path: str, csv_path: Path, defaults: dict) -> dict:
    target_path = _normalise_video_path(video_path)
    overrides = {}
    seen = set()

    with csv_path.open(newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        expected_fields = ["video_path", "config_key", "value"]
        if reader.fieldnames != expected_fields:
            raise ValueError(
                f"{csv_path} must have these columns: "
                f"{', '.join(expected_fields)}"
            )

        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise ValueError(f"Too many CSV fields on line {line_number}")
            fields = [
                (row.get(name) or "").strip() for name in expected_fields
            ]
            if not any(fields):
                continue
            path, key, raw = fields
            if not path or not key or not raw:
                raise ValueError(f"Missing CSV value on line {line_number}")
            if key not in defaults:
                raise ValueError(
                    f"Unknown config key {key!r} on line {line_number}"
                )

            path_key = _normalise_video_path(path)
            override_key = (path_key, key)
            if override_key in seen:
                raise ValueError(
                    f"Duplicate {key} override for {path!r} "
                    f"on line {line_number}"
                )
            seen.add(override_key)

            if path_key == target_path:
                overrides[key] = _parse_config_value(key, raw, defaults[key])

    return overrides


def _configuration_checks() -> list:
    return [
        (MIN_BLOB_AREA > 0, "MIN_BLOB_AREA must be > 0"),
        (MIN_BLOB_AREA < MAX_BLOB_AREA, "MIN_BLOB_AREA must be < MAX_BLOB_AREA"),
        (ARC_MIN_SAG_RATIO >= 0.0, "ARC_MIN_SAG_RATIO must be >= 0"),
        (0.0 < ROI_PERCENT <= 1.0, "ROI_PERCENT must be in (0, 1]"),
        (PROCESS_SCALE > 0.0, "PROCESS_SCALE must be > 0"),
        (FRAME_SKIP >= 1, "FRAME_SKIP must be >= 1"),
        (MORPH_KERNEL_SIZE[0] <= 3, "MORPH_KERNEL_SIZE should be <= (3,3) for tiny objects"),
        (TOPHAT_KERNEL_SIZE[0] > MORPH_KERNEL_SIZE[0], "TOPHAT kernel should be larger than MORPH kernel"),
        (FRAME_DIFF_GAP >= 1, "FRAME_DIFF_GAP must be >= 1"),
        (EXTRAPOLATION_STOP_FROM_BOTTOM_PX >= 0, "EXTRAPOLATION_STOP_FROM_BOTTOM_PX must be >= 0"),
        (MASK_COMBINE_MODE in ("or", "and", "tophat_and_any", "motion_primary"),
         "MASK_COMBINE_MODE must be or/and/tophat_and_any/motion_primary"),
    ]


_VIDEO_CONFIGS_CSV = Path(__file__).with_name("video_configs.csv")
_CONFIG_DEFAULTS = {
    name: value for name, value in globals().copy().items()
    if name.isupper() and not name.startswith("_") and name != "VIDEO_PATH"
}
globals().update(
    _load_video_overrides(VIDEO_PATH, _VIDEO_CONFIGS_CSV, _CONFIG_DEFAULTS)
)
for _passed, _message in _configuration_checks():
    if not _passed:
        raise ValueError(f"Invalid config for {VIDEO_PATH!r}: {_message}")


# =============================================================================
# SELF-TEST
# Run:  python config.py
# Prints every value so you can confirm the file loaded correctly.
# =============================================================================
if __name__ == "__main__":
    import sys

    flags = {
        "ENABLE_ROI"         : ENABLE_ROI,
        "ENABLE_CLAHE"       : ENABLE_CLAHE,
        "ENABLE_TOPHAT"      : ENABLE_TOPHAT,
        "ENABLE_FRAME_DIFF"  : ENABLE_FRAME_DIFF,
        "ENABLE_BG_SUB"      : ENABLE_BG_SUB,
        "ENABLE_MORPH_CLEAN" : ENABLE_MORPH_CLEAN,
        "ENABLE_BLOB_FILTER" : ENABLE_BLOB_FILTER,
        "ENABLE_TRAJECTORY"  : ENABLE_TRAJECTORY,
        "ENABLE_KALMAN"      : ENABLE_KALMAN,
        "ENABLE_TRAIL"       : ENABLE_TRAIL,
        "ENABLE_DEBUG_VIEW"  : ENABLE_DEBUG_VIEW,
        "TEMP_DISABLE_TRACKING": TEMP_DISABLE_TRACKING,
        "ENABLE_VELOCITY_CHECK": ENABLE_VELOCITY_CHECK,
        "ENABLE_SHAPE_DESCRIPTORS": ENABLE_SHAPE_DESCRIPTORS,
        "KALMAN_USE_GRAVITY" : KALMAN_USE_GRAVITY,
    }

    params = {
        "VIDEO_PATH"           : VIDEO_PATH,
        "ROI_PERCENT"          : ROI_PERCENT,
        "CLAHE_CLIP_LIMIT"     : CLAHE_CLIP_LIMIT,
        "CLAHE_TILE_GRID"      : CLAHE_TILE_GRID,
        "TOPHAT_KERNEL_SIZE"   : TOPHAT_KERNEL_SIZE,
        "TOPHAT_THRESHOLD"     : TOPHAT_THRESHOLD,
        "FRAME_DIFF_GAP"       : FRAME_DIFF_GAP,
        "FRAME_DIFF_THRESHOLD" : FRAME_DIFF_THRESHOLD,
        "MOG2_HISTORY"         : MOG2_HISTORY,
        "MOG2_VAR_THRESHOLD"   : MOG2_VAR_THRESHOLD,
        "MOG2_DETECT_SHADOWS"  : MOG2_DETECT_SHADOWS,
        "MASK_COMBINE_MODE"    : MASK_COMBINE_MODE,
        "MORPH_KERNEL_SIZE"    : MORPH_KERNEL_SIZE,
        "MIN_BLOB_AREA"        : MIN_BLOB_AREA,
        "MAX_BLOB_AREA"        : MAX_BLOB_AREA,
        "MIN_CIRCULARITY"      : MIN_CIRCULARITY,
        "MIN_SOLIDITY"         : MIN_SOLIDITY,
        "MAX_ASPECT_RATIO"     : MAX_ASPECT_RATIO,
        "TRAJECTORY_MIN_POINTS": TRAJECTORY_MIN_POINTS,
        "TRAJECTORY_MAX_RESIDUAL": TRAJECTORY_MAX_RESIDUAL,
        "KALMAN_MAX_DISTANCE"  : KALMAN_MAX_DISTANCE,
        "KALMAN_MAX_MISSING"   : KALMAN_MAX_MISSING,
        "KALMAN_GRAVITY_PIXELS_PER_FRAME2": KALMAN_GRAVITY_PIXELS_PER_FRAME2,
        "KALMAN_MAX_INNOVATION": KALMAN_MAX_INNOVATION,
        "VELOCITY_DX_MAX_VARIANCE": VELOCITY_DX_MAX_VARIANCE,
        "VELOCITY_DY_MIN_R2": VELOCITY_DY_MIN_R2,
        "VELOCITY_MAX_DIRECTION_FLIPS": VELOCITY_MAX_DIRECTION_FLIPS,
        "TRAJECTORY_MAX_ARC_RATIO": TRAJECTORY_MAX_ARC_RATIO,
        "TRAJECTORY_MAX_APEX_COUNT": TRAJECTORY_MAX_APEX_COUNT,
        "TRAJECTORY_MAX_SPEED_JITTER": TRAJECTORY_MAX_SPEED_JITTER,
        "TRAIL_LENGTH"         : TRAIL_LENGTH,
        "EXTRAPOLATION_STOP_FROM_BOTTOM_PX": EXTRAPOLATION_STOP_FROM_BOTTOM_PX,
    }

    print("\n" + "="*52)
    print("  config.py — self-test")
    print("="*52)

    print("\n[ Feature Flags ]")
    all_ok = True
    for name, val in flags.items():
        state = "ON " if val else "OFF"
        print(f"  {state}  {name}")

    print("\n[ Parameters ]")
    for name, val in params.items():
        print(f"  {name:<30} = {val}")

    # Basic sanity checks
    print("\n[ Sanity Checks ]")
    checks = _configuration_checks()
    all_ok = True
    for passed, msg in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {msg}")
        if not passed:
            all_ok = False

    print()
    if all_ok:
        print("  All checks passed. config.py is ready.\n")
        sys.exit(0)
    else:
        print("  One or more checks FAILED. Fix config.py before proceeding.\n")
        sys.exit(1)
