import unittest
from types import SimpleNamespace

import cv2
import numpy as np
from pydantic import ValidationError

from app.analyzer import Landmark, MediaPipeFullEstimator, PoseLandmark, _best_visible_side, _classify_capture_view, _depth_finding, _criteria_summary, _line_bar, _nearest_observed_index, _runs
from app.main import _report_chat_answer, review_depth
from app.schemas import DepthReview


def ramp(start, end, frames):
    step = (end - start) / max(frames - 1, 1)
    return [start + step * index for index in range(frames)]


class RepetitionDetectionTests(unittest.TestCase):
    fps = 30

    def test_counts_two_complete_cycles_once_each(self):
        trajectory = (
            [100] * 18 + ramp(100, 220, 22) + [220] * 10 + ramp(220, 100, 22)
            + [100] * 18 + ramp(100, 225, 22) + [225] * 10 + ramp(225, 100, 22) + [100] * 18
        )
        self.assertEqual(len(_runs(trajectory, self.fps)), 2)

    def test_does_not_turn_bottom_jitter_into_extra_repetitions(self):
        trajectory = [100] * 18 + ramp(100, 220, 22) + [220, 218, 221, 219, 220, 222, 219] * 3 + ramp(220, 100, 22) + [100] * 18
        self.assertEqual(len(_runs(trajectory, self.fps)), 1)

    def test_rejects_small_landmark_noise(self):
        trajectory = [100 + (index % 5) for index in range(120)]
        self.assertEqual(_runs(trajectory, self.fps), [])

    def test_accepts_complete_2d_landmark_capture_for_side_workflow(self):
        samples = [(0.20, 0.12)] * 30
        result = _classify_capture_view(samples, pose_frames=30, fps=self.fps)
        self.assertEqual(result["view"], "side")
        self.assertEqual(result["confidence"], "medium")

    def test_accepts_occluded_2d_landmark_capture_conservatively(self):
        samples = [(0.24, 0.19)] * 3
        result = _classify_capture_view(samples, pose_frames=30, fps=self.fps)
        self.assertEqual(result["view"], "side")
        self.assertEqual(result["confidence"], "low")

    def test_marks_insufficient_landmarks_as_unknown(self):
        result = _classify_capture_view([], pose_frames=3, fps=self.fps)
        self.assertEqual(result["view"], "unknown")

    def test_prefers_horizontal_line_near_the_shoulders(self):
        frame = np.zeros((300, 500, 3), dtype=np.uint8)
        cv2.line(frame, (20, 50), (480, 50), (255, 255, 255), 3)
        cv2.line(frame, (20, 150), (480, 150), (255, 255, 255), 3)
        line = _line_bar(frame, expected_y=150, expected_x=250)
        self.assertIsNotNone(line)
        self.assertLessEqual(abs(((line[1] + line[3]) / 2) - 150), 5)

    def test_uses_best_visible_body_side(self):
        landmarks = [Landmark(.5, .5, .1) for _ in range(33)]
        P = PoseLandmark
        for index in (P.LEFT_HIP, P.LEFT_KNEE, P.LEFT_ANKLE, P.LEFT_SHOULDER, P.LEFT_FOOT_INDEX):
            landmarks[index] = Landmark(.5, .5, .4)
        for index in (P.RIGHT_HIP, P.RIGHT_KNEE, P.RIGHT_ANKLE, P.RIGHT_SHOULDER, P.RIGHT_FOOT_INDEX):
            landmarks[index] = Landmark(.5, .5, .9)
        confidence, side, *_ = _best_visible_side(landmarks, 1000, 1000)
        self.assertEqual(side, "right")
        self.assertEqual(confidence, .9)

    def test_mediapipe_full_adapter_preserves_normalized_landmarks(self):
        estimator = object.__new__(MediaPipeFullEstimator)
        source = [SimpleNamespace(x=.25, y=.10, visibility=.9) for _ in range(33)]
        estimator._model = SimpleNamespace(
            process=lambda frame: SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=source))
        )

        landmarks = estimator.process(np.zeros((200, 400, 3), dtype=np.uint8))

        self.assertIsNotNone(landmarks)
        self.assertEqual(len(landmarks), 33)
        self.assertAlmostEqual(landmarks[PoseLandmark.LEFT_SHOULDER].x, .25)
        self.assertAlmostEqual(landmarks[PoseLandmark.LEFT_SHOULDER].y, .10)
        self.assertAlmostEqual(landmarks[PoseLandmark.LEFT_SHOULDER].visibility, .9)

    def test_criteria_summary_keeps_mixed_evidence_explicit(self):
        findings = [
            {"criterion": "depth", "title": "Depth below parallel", "source_pages": [2], "status": "meets_standard"},
            {"criterion": "depth", "title": "Depth below parallel", "source_pages": [2], "status": "does_not_meet_standard"},
            {"criterion": "back_angle", "title": "Back angle", "source_pages": [32], "status": "observed"},
        ]
        summary = {entry["criterion"]: entry for entry in _criteria_summary(findings)}
        self.assertEqual(summary["depth"]["conclusion"], "mixed_evidence")
        self.assertEqual(summary["back_angle"]["conclusion"], "observed")

    def test_depth_uses_visible_same_side_hip_and_knee(self):
        criterion = {"id": "depth", "title": "Depth", "feedback": "", "source_pages": [2],
                     "technical_measurement": {"metric": "pose_hip_minus_pose_knee_pixels"}}
        landmarks = [Landmark(0, 0, .1)] * 33
        landmarks[PoseLandmark.RIGHT_KNEE] = Landmark(.4, .5, .95)
        for hip_y, expected in ((.52, "meets_standard"), (.5, "does_not_meet_standard"),
                                (.48, "does_not_meet_standard")):
            with self.subTest(hip_y=hip_y):
                landmarks[PoseLandmark.RIGHT_HIP] = Landmark(.3, hip_y, .92)
                finding = _depth_finding(landmarks, 1000, criterion, 1, 2.0)
                self.assertEqual(finding["status"], expected)
                self.assertEqual(finding["measurement"]["landmark_side"], "right")
        landmarks[PoseLandmark.RIGHT_KNEE] = Landmark(.4, .5, .2)
        self.assertEqual(_depth_finding(landmarks, 1000, criterion, 1, 2.0)["status"], "cannot_assess")

    def test_uses_nearest_sampled_evidence_at_a_detected_bottom(self):
        values = [None, "frame-1", None, None, "frame-4", None]
        self.assertEqual(_nearest_observed_index(values, 3, 2), 4)
        self.assertIsNone(_nearest_observed_index(values, 3, 0))

    def test_depth_review_coordinates_must_be_normalized(self):
        review = DepthReview(repetition=1, hip_crease_y=.65, patella_top_y=.60)
        self.assertEqual(review.repetition, 1)
        with self.assertRaises(ValidationError):
            DepthReview(repetition=1, hip_crease_y=1.1, patella_top_y=.60)

    def test_manual_depth_review_replaces_only_the_depth_proxy(self):
        video = SimpleNamespace(
            id="video-1", user_id=7, original_name="sample.mp4", status="complete", progress=100, error=None,
            report={
                "summary": {"repetitions_detected": 1},
                "repetitions": [{"number": 1, "bottom_timestamp_seconds": 1.0}],
                "findings": [{
                    "repetition": 1, "criterion": "depth", "title": "Depth below parallel", "source_pages": [2],
                    "status": "cannot_assess", "measurement": None, "confidence": .4,
                    "explanation": "Pose proxy was uncertain.", "feedback": "Original feedback.",
                }],
            },
        )

        class Database:
            def get(self, *_): return video
            def commit(self): pass
            def refresh(self, *_): pass

        result = review_depth("video-1", DepthReview(repetition=1, hip_crease_y=.66, patella_top_y=.60), SimpleNamespace(id=7), Database())
        finding = result["report"]["findings"][0]
        self.assertEqual(finding["status"], "meets_standard")
        self.assertEqual(finding["measurement"]["assessment_method"], "user_confirmed_reference_landmarks")

    def test_manual_depth_review_can_record_a_clear_shallow_squat(self):
        video = SimpleNamespace(
            id="video-1", user_id=7, original_name="sample.mp4", status="complete", progress=100, error=None,
            report={"summary": {}, "repetitions": [{"number": 1}], "findings": [{
                "repetition": 1, "criterion": "depth", "title": "Depth below parallel", "source_pages": [2],
                "status": "cannot_assess", "measurement": None, "confidence": .4, "explanation": "", "feedback": "",
            }]},
        )

        class Database:
            def get(self, *_): return video
            def commit(self): pass
            def refresh(self, *_): pass

        result = review_depth("video-1", DepthReview(repetition=1, hip_crease_y=.55, patella_top_y=.60), SimpleNamespace(id=7), Database())
        self.assertEqual(result["report"]["findings"][0]["status"], "does_not_meet_standard")

    def test_manual_depth_review_scores_level_landmarks(self):
        video = SimpleNamespace(
            id="video-1", user_id=7, original_name="sample.mp4", status="complete", progress=100, error=None,
            report={"summary": {}, "repetitions": [{"number": 1}], "findings": [{
                "repetition": 1, "criterion": "depth", "title": "Depth below parallel", "source_pages": [2],
                "status": "cannot_assess", "measurement": None, "confidence": .4, "explanation": "", "feedback": "",
            }]},
        )

        class Database:
            def get(self, *_): return video
            def commit(self): pass
            def refresh(self, *_): pass

        result = review_depth("video-1", DepthReview(repetition=1, hip_crease_y=.600, patella_top_y=.600), SimpleNamespace(id=7), Database())
        self.assertEqual(result["report"]["findings"][0]["status"], "does_not_meet_standard")

    def test_report_coach_answers_from_the_requested_rep_and_criterion(self):
        report = {
            "summary": {"repetitions_detected": 2},
            "findings": [
                {
                    "repetition": 1, "criterion": "depth", "title": "Depth below parallel",
                    "status": "meets_standard", "timestamp_seconds": 1.2, "source_pages": [2],
                    "explanation": "The depth standard was met.", "feedback": "Keep the same control.",
                },
                {
                    "repetition": 2, "criterion": "depth", "title": "Depth below parallel",
                    "status": "does_not_meet_standard", "timestamp_seconds": 3.4, "source_pages": [2],
                    "explanation": "The recorded bottom was above parallel.", "feedback": "Reach full depth.",
                },
            ],
        }
        answer = _report_chat_answer(report, "Why did rep 2 fail depth and how can I improve it?")
        self.assertIn("Rep 2 at 3.4s", answer["answer"])
        self.assertIn("Reach full depth.", answer["answer"])
        self.assertNotIn("Rep 1", answer["answer"])
        self.assertEqual(answer["citations"], [{"repetition": 2, "timestamp_seconds": 3.4, "source_pages": [2]}])

    def test_report_coach_does_not_invent_an_undetected_rep(self):
        answer = _report_chat_answer({"findings": []}, "How was rep 4?")
        self.assertIn("Rep 4 was not detected", answer["answer"])
        self.assertEqual(answer["citations"], [])


if __name__ == "__main__":
    unittest.main()
