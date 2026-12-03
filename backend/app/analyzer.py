"""Conservative side-view squat analysis using MediaPipe Pose Full landmarks."""
from dataclasses import dataclass
from enum import IntEnum
import json
import math
import os
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg
# Keep normal TensorFlow Lite delegate notices out of API/background-task logs;
# real MediaPipe errors are still emitted.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_configured_media_root = os.getenv("MEDIA_ROOT")
# Keep media rooted in this project regardless of the directory from which
# Uvicorn was started. The Docker-era value is intentionally treated as local.
if _configured_media_root in {None, "", "/app/media"}:
    MEDIA_ROOT = PROJECT_ROOT / "media"
else:
    _media_path = Path(_configured_media_root)
    MEDIA_ROOT = _media_path if _media_path.is_absolute() else (PROJECT_ROOT / _media_path).resolve()
SKILL_PATH = Path(os.getenv("REFERENCE_SKILL_PATH", str(PROJECT_ROOT / "reference" / "squat_reference_skill.json")))
# Pose and Hough inference are the expensive parts of analysis. Ten samples per
# second preserves a 100 ms temporal resolution (well below the duration of a
# squat bottom) while keeping CPU analysis responsive for normal uploads.
ANALYSIS_SAMPLE_FPS = max(5.0, float(os.getenv("ANALYSIS_SAMPLE_FPS", "10")))


class PoseLandmark(IntEnum):
    """The MediaPipe Pose 33-landmark index layout used by this analyzer."""

    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_EAR = 7
    RIGHT_EAR = 8
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_HEEL = 29
    RIGHT_HEEL = 30
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
    # The forward foot landmark is used for the 2-D mid-foot estimate.
    LEFT_BIG_TOE = 31
    RIGHT_BIG_TOE = 32


@dataclass(frozen=True)
class Landmark:
    """A normalized pose landmark using the existing analyzer interface."""

    x: float
    y: float
    visibility: float


class MediaPipeFullEstimator:
    """Run MediaPipe Pose Full (complexity 1) over each decoded video frame."""

    def __init__(self):
        try:
            # MediaPipe complexity levels are Lite=0, Full=1, Heavy=2.
            # The requested Full model is deliberately selected here.
            self._model = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                enable_segmentation=False,
                min_detection_confidence=.55,
                min_tracking_confidence=.55,
            )
        except Exception as exc:
            raise RuntimeError(f"MediaPipe Pose Full could not be initialized: {exc}") from exc

    def process(self, frame):
        result = self._model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not result.pose_landmarks:
            return None
        return [
            Landmark(
                x=float(landmark.x),
                y=float(landmark.y),
                visibility=float(landmark.visibility),
            )
            for landmark in result.pose_landmarks.landmark
        ]

    def close(self):
        self._model.close()


_POSE_CONNECTIONS = (
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.RIGHT_SHOULDER),
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_ELBOW),
    (PoseLandmark.LEFT_ELBOW, PoseLandmark.LEFT_WRIST),
    (PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_ELBOW),
    (PoseLandmark.RIGHT_ELBOW, PoseLandmark.RIGHT_WRIST),
    (PoseLandmark.LEFT_SHOULDER, PoseLandmark.LEFT_HIP),
    (PoseLandmark.RIGHT_SHOULDER, PoseLandmark.RIGHT_HIP),
    (PoseLandmark.LEFT_HIP, PoseLandmark.RIGHT_HIP),
    (PoseLandmark.LEFT_HIP, PoseLandmark.LEFT_KNEE),
    (PoseLandmark.LEFT_KNEE, PoseLandmark.LEFT_ANKLE),
    (PoseLandmark.LEFT_ANKLE, PoseLandmark.LEFT_BIG_TOE),
    (PoseLandmark.LEFT_ANKLE, PoseLandmark.LEFT_HEEL),
    (PoseLandmark.RIGHT_HIP, PoseLandmark.RIGHT_KNEE),
    (PoseLandmark.RIGHT_KNEE, PoseLandmark.RIGHT_ANKLE),
    (PoseLandmark.RIGHT_ANKLE, PoseLandmark.RIGHT_BIG_TOE),
    (PoseLandmark.RIGHT_ANKLE, PoseLandmark.RIGHT_HEEL),
)


def _draw_pose(frame, landmarks, score_threshold=.45):
    """Draw only the functional body skeleton; no trajectory or face traces."""

    height, width = frame.shape[:2]
    for first, second in _POSE_CONNECTIONS:
        if landmarks[first].visibility >= score_threshold and landmarks[second].visibility >= score_threshold:
            cv2.line(frame, _point(landmarks[first], width, height)[:2], _point(landmarks[second], width, height)[:2], (40, 170, 255), 2)
    for landmark in landmarks:
        if landmark.visibility >= score_threshold:
            cv2.circle(frame, _point(landmark, width, height)[:2], 3, (40, 230, 120), -1)

def _point(landmark, width, height):
    return (int(landmark.x * width), int(landmark.y * height), float(landmark.visibility))

def _angle(a, b, c):
    ba, bc = np.array(a[:2]) - np.array(b[:2]), np.array(c[:2]) - np.array(b[:2])
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom == 0: return None
    return float(math.degrees(math.acos(np.clip(np.dot(ba, bc) / denom, -1, 1))))

def _line_bar(frame, expected_y=None, expected_x=None):
    """Find a plausible horizontal bar segment near the lifter's shoulder.

    Gyms contain many horizontal edges. A line is only useful if it is near
    the pose-estimated shoulder in both axes; an unconstrained Hough line can
    otherwise jump between a rack, mirror, floor, or plate edge on every frame.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lines = cv2.HoughLinesP(cv2.Canny(gray, 50, 150), 1, np.pi / 180, 60,
                            minLineLength=max(60, frame.shape[1] // 7), maxLineGap=30)
    if lines is None: return None
    candidates = []
    for x1, y1, x2, y2 in lines[:, 0]:
        length = math.hypot(x2-x1, y2-y1)
        midpoint_y = (y1 + y2) / 2
        if length and abs(y2-y1) / length < .12:
            if expected_y is not None and abs(midpoint_y - expected_y) > frame.shape[0] * .12:
                continue
            distance_penalty = abs(midpoint_y - expected_y) * 2 if expected_y is not None else 0
            if expected_x is not None:
                closest_x = min(max(expected_x, min(x1, x2)), max(x1, x2))
                horizontal_distance = abs(closest_x - expected_x)
                if horizontal_distance > frame.shape[1] * .15:
                    continue
                distance_penalty += horizontal_distance * 2
            candidates.append((length - distance_penalty, (int(x1), int(y1), int(x2), int(y2))))
    return max(candidates, default=(0, None))[1]


def _encode_browser_video(source_path: Path, output_path: Path):
    """Convert OpenCV's intermediate video to the H.264 browser baseline.

    OpenCV's MP4V output is not consistently playable in Chrome on Windows,
    which can show a black player despite a valid analysis file. imageio-ffmpeg
    supplies a local ffmpeg executable with the Python environment, avoiding a
    system-wide ffmpeg installation.
    """
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(source_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not output_path.is_file() or output_path.stat().st_size == 0:
        message = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown encoder error"
        raise RuntimeError(f"Could not create a browser-compatible annotated video: {message}")


def _mark_rep_bottoms(source_path: Path, output_path: Path, bottoms, fps, width, height):
    """Add visible bottom-frame evidence to the already-annotated video."""
    capture = cv2.VideoCapture(str(source_path))
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not capture.isOpened() or not writer.isOpened():
        capture.release()
        writer.release()
        raise ValueError("Could not add repetition markers to the annotated video")

    marker_frames = max(2, int(round(fps * .18)))
    marker_by_frame = {frame: number for number, frame in enumerate(bottoms, 1)}
    frame_index = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            nearby = [
                (abs(frame_index - bottom), number)
                for bottom, number in marker_by_frame.items()
                if abs(frame_index - bottom) <= marker_frames
            ]
            if nearby:
                _, repetition = min(nearby)
                label = f"REP {repetition} BOTTOM"
                cv2.rectangle(frame, (14, 14), (250, 52), (24, 24, 24), -1)
                cv2.rectangle(frame, (14, 14), (250, 52), (80, 240, 200), 2)
                cv2.putText(frame, label, (25, 40), cv2.FONT_HERSHEY_SIMPLEX, .62, (80, 240, 200), 2)
            writer.write(frame)
            frame_index += 1
    finally:
        capture.release()
        writer.release()


def _criteria_summary(findings):
    """Summarize measured evidence without inventing an overall technique score."""
    grouped = {}
    for finding in findings:
        entry = grouped.setdefault(finding["criterion"], {
            "criterion": finding["criterion"],
            "title": finding["title"],
            "source_pages": finding["source_pages"],
            "status_counts": {},
        })
        entry["status_counts"][finding["status"]] = entry["status_counts"].get(finding["status"], 0) + 1

    summary = []
    for entry in grouped.values():
        counts = entry["status_counts"]
        assessed = counts.get("meets_standard", 0) + counts.get("does_not_meet_standard", 0)
        if assessed == 0:
            conclusion = "observed" if counts.get("observed", 0) else "insufficient_evidence"
        elif counts.get("does_not_meet_standard", 0) == 0:
            conclusion = "meets_standard"
        elif counts.get("meets_standard", 0) == 0:
            conclusion = "does_not_meet_standard"
        else:
            conclusion = "mixed_evidence"
        entry["conclusion"] = conclusion
        summary.append(entry)
    return summary


def _classify_capture_view(samples, pose_frames, fps):
    """Accept a sufficiently observed recording as the required side-view input.

    MediaPipe Pose Full supplies 33 body landmarks, but its relative depth is
    not a calibrated camera measurement. It is therefore not defensible to
    claim that a frontal recording can be separated from a side recording by a
    guessed pixel ratio. The product intentionally has one side-view workflow;
    this guard rejects only recordings without enough complete body evidence to
    analyse safely.
    """
    minimum_samples = max(8, int(fps * .35))
    if pose_frames < minimum_samples:
        return {"view": "unknown", "confidence": "low", "reason": "Landmarks were insufficient to establish a full-body movement record."}
    if len(samples) >= minimum_samples:
        shoulder_ratio = float(np.median([sample[0] for sample in samples]))
        hip_ratio = float(np.median([sample[1] for sample in samples]))
        return {
            "view": "side", "confidence": "medium",
            "shoulder_span_to_body_height": round(shoulder_ratio, 3),
            "hip_span_to_body_height": round(hip_ratio, 3),
            "reason": "Upload a side-view recording for the source-derived side-view criteria.",
        }
    return {
        "view": "side", "confidence": "low",
        "reason": "The body was detected but some paired landmarks were occluded; only confidence-gated measurements will be reported.",
    }


def _runs(values, fps):
    """Return only complete, visually distinct down-and-up squat cycles.

    A raw landmark can jitter by several pixels or remain at the bottom for many
    frames. Counting every local maximum therefore double-counts a single squat.
    This detector smooths the hip trajectory, requires movement on both sides of
    a candidate bottom, and uses non-maximum suppression to retain one bottom
    per sustained movement cycle. It deliberately rejects ambiguous motion.
    """
    observed = np.array([np.nan if value is None else float(value) for value in values])
    valid = np.flatnonzero(~np.isnan(observed))
    if len(valid) < max(12, int(fps * 0.75)):
        return []

    # Interpolate only landmark gaps shorter than 0.25 seconds. Longer gaps make
    # a movement unassessable rather than fabricating a smooth rep trajectory.
    signal = observed.copy()
    for start, end in zip(valid[:-1], valid[1:]):
        if end - start > 1 and end - start <= max(2, int(fps * .25)):
            signal[start + 1:end] = np.linspace(signal[start], signal[end], end - start + 1)[1:-1]
    valid = np.flatnonzero(~np.isnan(signal))
    if len(valid) < max(12, int(fps * 0.75)):
        return []
    signal = np.interp(np.arange(len(signal)), valid, signal[valid])

    # A ~0.2-second centred average removes landmark jitter without flattening a
    # normal squat cycle.
    smooth_window = max(3, int(round(fps * .20)) | 1)
    smooth = np.convolve(signal, np.ones(smooth_window) / smooth_window, mode="same")
    edge = smooth_window // 2
    smooth[:edge] = smooth[edge]
    smooth[-edge:] = smooth[-edge - 1]

    motion_range = float(np.percentile(smooth, 95) - np.percentile(smooth, 5))
    if motion_range < 12:
        return []
    neighbourhood = max(3, int(round(fps * .35)))
    cycle_window = max(neighbourhood + 1, int(round(fps * .90)))
    required_excursion = max(8.0, motion_range * .18)
    candidates = []
    for index in range(neighbourhood, len(smooth) - neighbourhood):
        local = smooth[index - neighbourhood:index + neighbourhood + 1]
        local_maxima = np.flatnonzero(np.isclose(local, local.max()))
        plateau_center = index - neighbourhood + int(local_maxima[len(local_maxima) // 2])
        if index != plateau_center:
            continue
        before = smooth[max(0, index - cycle_window):index]
        after = smooth[index + 1:min(len(smooth), index + cycle_window + 1)]
        if len(before) == 0 or len(after) == 0:
            continue
        # A bottom must be preceded by a descent and followed by an ascent of a
        # meaningful fraction of this recording's observed movement range.
        left_excursion = smooth[index] - before.min()
        right_excursion = smooth[index] - after.min()
        # A recording may begin while the lifter is already in the bottom.
        # Count that first ascent only if the visible bottom is among the lowest
        # positions in the clip and the following ascent is substantial.
        begins_at_bottom = index <= cycle_window and smooth[index] >= np.percentile(smooth, 75)
        if (left_excursion >= required_excursion or begins_at_bottom) and right_excursion >= required_excursion:
            candidates.append(index)

    # One squat can form a broad bottom plateau or several nearby local maxima.
    # Keep the deepest candidate in each 0.9-second interval, then restore time
    # order. This is deliberately conservative to avoid inflated rep totals.
    separation = max(8, int(round(fps * .90)))
    accepted = []
    for index in sorted(candidates, key=lambda value: smooth[value], reverse=True):
        if all(abs(index - existing) >= separation for existing in accepted):
            accepted.append(index)
    return sorted(accepted)

def _finding(criterion, rep, status, timestamp, measurement, confidence, note):
    return {"repetition": rep, "criterion": criterion["id"], "title": criterion["title"],
            "source_pages": criterion["source_pages"], "status": status, "timestamp_seconds": timestamp,
            "measurement": measurement, "confidence": round(confidence, 2), "explanation": note,
            "feedback": criterion["feedback"]}


def _best_visible_side(landmarks, width, height):
    """Return the better-observed left/right leg chain for a side recording.

    MediaPipe labels anatomical left/right, not the side closest to a camera.
    Choosing the more visible chain avoids making every score depend on an
    occluded leg merely because it happens to be labelled left.
    """
    P = PoseLandmark
    candidates = []
    for label, hip_id, knee_id, ankle_id, shoulder_id, foot_id in (
        ("left", P.LEFT_HIP, P.LEFT_KNEE, P.LEFT_ANKLE, P.LEFT_SHOULDER, P.LEFT_FOOT_INDEX),
        ("right", P.RIGHT_HIP, P.RIGHT_KNEE, P.RIGHT_ANKLE, P.RIGHT_SHOULDER, P.RIGHT_FOOT_INDEX),
    ):
        hip, knee, ankle, shoulder, foot = (
            _point(landmarks[index], width, height)
            for index in (hip_id, knee_id, ankle_id, shoulder_id, foot_id)
        )
        confidence = min(point[2] for point in (hip, knee, ankle, shoulder, foot))
        candidates.append((confidence, label, hip, knee, ankle, shoulder, foot))
    return max(candidates, key=lambda candidate: candidate[0])


def _depth_finding(landmarks, height, criterion, rep, timestamp):
    P = PoseLandmark
    sides = (("left", P.LEFT_HIP, P.LEFT_KNEE), ("right", P.RIGHT_HIP, P.RIGHT_KNEE))
    side, hip_idx, knee_idx = max(
        sides, key=lambda pair: min(landmarks[pair[1]].visibility, landmarks[pair[2]].visibility)
    )
    hip, knee = landmarks[hip_idx], landmarks[knee_idx]
    confidence = min(hip.visibility, knee.visibility)
    if confidence < .6:
        return _finding(criterion, rep, "cannot_assess", timestamp, None, confidence,
                        "The hip and knee could not be located reliably at the bottom.")
    delta = (hip.y - knee.y) * height
    status = "meets_standard" if delta > 0 else "does_not_meet_standard"
    position = "below" if delta > 0 else "above" if delta < 0 else "level with"
    measurement = {criterion["technical_measurement"]["metric"]: round(delta, 2), "landmark_side": side}
    return _finding(criterion, rep, status, timestamp, measurement, confidence,
                    f"At the bottom, the estimated {side} hip is {position} the knee. "
                    "These pose landmarks approximate the hip crease and top of the patella.")


def _nearest_observed_index(values, index, maximum_distance):
    """Find evidence nearest a detected bottom without crossing a long gap."""
    start = max(0, index - maximum_distance)
    end = min(len(values), index + maximum_distance + 1)
    candidates = [candidate for candidate in range(start, end) if values[candidate] is not None]
    return min(candidates, key=lambda candidate: abs(candidate - index)) if candidates else None

def analyze(video_path: str, output_path: str, set_progress):
    skill = json.loads(SKILL_PATH.read_text(encoding="utf-8"))
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not width or not height or total < 8: raise ValueError("Video could not be decoded or is too short")
    intermediate_path = Path(output_path).with_name("annotated-working.mp4")
    output_file = Path(output_path)
    intermediate_path.unlink(missing_ok=True)
    output_file.unlink(missing_ok=True)
    # Create the model before opening a video writer. A model failure must not
    # leave an open MP4 file behind.
    pose = MediaPipeFullEstimator()
    writer = cv2.VideoWriter(str(intermediate_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        pose.close()
        cap.release()
        raise ValueError("Could not create the annotated video stream")
    frames, hips, bars, view_samples = [], [], [], []
    pose_frames = 0
    idx = 0
    sample_stride = max(1, int(round(fps / min(fps, ANALYSIS_SAMPLE_FPS))))
    try:
        while True:
            ok, frame = cap.read()
            if not ok: break
            # Keep the output at the source frame rate, but run expensive vision
            # only at the configured cadence. The short gaps are interpolated by
            # _runs; findings later use the closest sampled evidence frame.
            if idx % sample_stride:
                hips.append(None)
                bars.append(None)
                frames.append(None)
                writer.write(frame)
                idx += 1
                if idx % 10 == 0: set_progress(min(85, 10 + int(75 * idx / total)))
                continue
            # Estimate the bar independently in each frame rather than carrying a stale
            # line forward; a missing estimate is safer than an overlay that drifts.
            landmarks, bar = pose.process(frame), None
            if landmarks:
                pose_frames += 1
                _draw_pose(frame, landmarks)
                P = PoseLandmark
                left_hip, right_hip = landmarks[P.LEFT_HIP], landmarks[P.RIGHT_HIP]
                visible_hips = [hip.y * height for hip in (left_hip, right_hip) if hip.visibility >= .5]
                hips.append(float(np.mean(visible_hips)) if visible_hips else None)
                required = [landmarks[item] for item in (P.LEFT_SHOULDER, P.RIGHT_SHOULDER, P.LEFT_HIP, P.RIGHT_HIP, P.LEFT_ANKLE, P.RIGHT_ANKLE)]
                if min(point.visibility for point in required) >= .55:
                    left_shoulder, right_shoulder, _, _, left_ankle, right_ankle = required
                    body_height = abs(((left_ankle.y + right_ankle.y) / 2) - ((left_shoulder.y + right_shoulder.y) / 2))
                    if body_height > .05:
                        view_samples.append((
                            abs(left_shoulder.x - right_shoulder.x) / body_height,
                            abs(left_hip.x - right_hip.x) / body_height,
                        ))
            else: hips.append(None)
            shoulder_reference = None
            if landmarks:
                P = PoseLandmark
                shoulders = [landmarks[P.LEFT_SHOULDER], landmarks[P.RIGHT_SHOULDER]]
                shoulder_positions = [shoulder.y * height for shoulder in shoulders if shoulder.visibility >= .5]
                shoulder_x_positions = [shoulder.x * width for shoulder in shoulders if shoulder.visibility >= .5]
                if shoulder_positions and shoulder_x_positions:
                    shoulder_reference = (float(np.mean(shoulder_x_positions)), float(np.mean(shoulder_positions)))
                    bar = _line_bar(frame, shoulder_reference[1], shoulder_reference[0])
            else:
                bar = _line_bar(frame)
            if bar:
                cv2.line(frame, bar[:2], bar[2:], (255, 170, 20), 3)
                cv2.putText(frame, "bar estimate", (bar[0], max(20, bar[1]-8)), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,170,20), 1)
            bars.append(bar)
            frames.append(landmarks)
            writer.write(frame); idx += 1
            if idx % 10 == 0: set_progress(min(85, 10 + int(75 * idx / total)))
    finally:
        # OpenCV and MediaPipe keep native handles. Always release them, including
        # when one malformed frame or an inference error interrupts processing.
        pose.close()
        cap.release()
        writer.release()
    capture = _classify_capture_view(view_samples, pose_frames, fps)
    bottoms = _runs(hips, fps) if capture["view"] == "side" else []
    bottoms_path = intermediate_path.with_name("annotated-bottoms-working.mp4")
    bottoms_path.unlink(missing_ok=True)
    try:
        source_for_encoding = intermediate_path
        if bottoms:
            _mark_rep_bottoms(intermediate_path, bottoms_path, bottoms, fps, width, height)
            source_for_encoding = bottoms_path
        _encode_browser_video(source_for_encoding, output_file)
    finally:
        intermediate_path.unlink(missing_ok=True)
        bottoms_path.unlink(missing_ok=True)
    set_progress(90)
    if capture["view"] != "side":
        set_progress(100)
        return {
            "skill_version": skill["version"],
            "summary": {
                "repetitions_detected": 0,
                "analysis_mode": "side_view_required",
                "pose_estimation_model": "MediaPipe Pose Full (33 landmarks, model complexity 1)",
                "criteria_summary": [],
                "notice": "This application assesses barbell squats from a side view only. Record a stable side view with the full body, feet, and bar visible.",
            },
            "repetitions": [], "findings": [],
        }
    criteria = {x["id"]: x for x in skill["criteria"]}
    findings, reps = [], []
    if not bottoms:
        set_progress(100)
        return {
            "skill_version": skill["version"],
            "summary": {
                "repetitions_detected": 0,
                "analysis_mode": "movement_not_detected",
                "pose_estimation_model": "MediaPipe Pose Full (33 landmarks, model complexity 1)",
                "criteria_summary": [],
                "notice": "No complete, confidence-gated squat cycle was detected. No technique conclusion was generated.",
            }, "repetitions": [], "findings": [],
        }
    for rep_number, bottom in enumerate(bottoms, 1):
        evidence_frame = _nearest_observed_index(frames, bottom, sample_stride)
        lm = frames[evidence_frame] if evidence_frame is not None else None
        t = round(bottom / fps, 2)
        reps.append({"number": rep_number, "bottom_timestamp_seconds": t, "bottom_frame": bottom})
        if not lm:
            for criterion in criteria.values():
                findings.append(_finding(criterion, rep_number, "cannot_assess", t, None, 0, "No reliable pose was detected at this movement bottom."))
            continue

        visible, body_side, hip, knee, ankle, shoulder, foot = _best_visible_side(lm, width, height)
        findings.append(_depth_finding(lm, height, criteria["depth"], rep_number, t))
        torso = _angle(shoulder, hip, ankle)
        findings.append(_finding(criteria["back_angle"], rep_number, "observed", t,
            {"shoulder_hip_ankle_angle_degrees": round(torso, 1) if torso is not None else None, "landmark_side": body_side}, visible,
            "Observed at the detected bottom. The source provides qualitative back-angle guidance, not a defensible numerical pass/fail threshold."))
        ascent_frame = min(len(frames) - 1, bottom + max(3, int(round(fps * .20))))
        ascent_evidence_frame = _nearest_observed_index(frames, ascent_frame, sample_stride)
        ascent_landmarks = frames[ascent_evidence_frame] if ascent_evidence_frame is not None else None
        if ascent_landmarks:
            _, ascent_side, ascent_hip, _, _, ascent_shoulder, _ = _best_visible_side(ascent_landmarks, width, height)
            ascent_confidence = min(visible, ascent_hip[2], ascent_shoulder[2])
            hip_ascent = hip[1] - ascent_hip[1]
            shoulder_ascent = shoulder[1] - ascent_shoulder[1]
            if ascent_confidence >= .6 and max(hip_ascent, shoulder_ascent) >= 4:
                hip_status = "meets_standard" if hip_ascent >= shoulder_ascent else "does_not_meet_standard"
                findings.append(_finding(criteria["hip_drive"], rep_number, hip_status, t,
                    {"hip_ascent_pixels": hip_ascent, "shoulder_ascent_pixels": shoulder_ascent, "landmark_side": f"{body_side}->{ascent_side}"}, ascent_confidence,
                    "Compares the first observed ascent from the bottom. The source describes hip drive as the hips rising rather than the chest lifting first."))
            else:
                findings.append(_finding(criteria["hip_drive"], rep_number, "cannot_assess", t, None, ascent_confidence, "Early-ascent landmark motion was too small or uncertain."))
        else:
            findings.append(_finding(criteria["hip_drive"], rep_number, "cannot_assess", t, None, visible, "No reliable landmarks were available after the bottom."))
        bar_index = _nearest_observed_index(bars, bottom, sample_stride)
        bar = bars[bar_index] if bar_index is not None else None
        if bar and lm and visible >= .6:
            midfoot = (ankle[0] + foot[0]) / 2
            # A Hough segment can cover only one half of a bar, so its midpoint
            # is not the bar's physical centre. Use the segment point nearest
            # the shoulder instead: it is the defensible 2-D bar reference.
            bar_reference = min(max(shoulder[0], min(bar[0], bar[2])), max(bar[0], bar[2]))
            offset = round(bar_reference - midfoot, 1)
            technical = criteria["bar_path"]["technical_measurement"]
            allowance = round(width * technical["max_tracking_offset_fraction_of_frame_width"], 1)
            bar_status = "meets_standard" if abs(offset) <= allowance else "does_not_meet_standard"
            findings.append(_finding(criteria["bar_path"], rep_number, bar_status, t,
                {technical["metric"]: offset, "tracking_uncertainty_pixels": allowance, "landmark_side": body_side}, min(visible, .75),
                f"The bar reference nearest the shoulder is {offset}px from the estimated foot midpoint. {technical['limitation']}"))
        else: findings.append(_finding(criteria["bar_path"], rep_number, "cannot_assess", t, None, 0, "The bar or foot landmarks were not reliably visible."))
        for criterion in criteria.values():
            if "side" not in criterion.get("supported_views", []):
                findings.append(_finding(
                    criterion, rep_number, "cannot_assess", t, None, 0,
                    "This criterion requires a camera angle or visual detail that a single side-view recording cannot establish reliably. No score was inferred."
                ))
    set_progress(100)
    return {
        "skill_version": skill["version"],
        "summary": {
            "repetitions_detected": len(reps),
            "analysis_mode": "side_view_assessment",
            "pose_estimation_model": "MediaPipe Pose Full (33 landmarks, model complexity 1)",
            "criteria_summary": _criteria_summary(findings),
            "notice": "Measurements are video estimates. The source skill determines which criteria can be assessed from this side view.",
        },
        "repetitions": reps,
        "findings": findings,
    }
