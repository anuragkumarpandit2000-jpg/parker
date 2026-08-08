"""
Magic Hands — real-time webcam hand-tracking with a glowing skeleton overlay
and a fading "magic dust" trail on the fingertips, triggered by voice command
(e.g. "Parker, magic karo") and stopped the same way ("stop magic" / "band karo").

Runs entirely in a background thread so it never blocks the main voice loop.
Uses MediaPipe Hands for landmark detection + OpenCV for rendering.
"""

from __future__ import annotations

import threading
import time
from collections import deque

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False

try:
    import mediapipe as mp
    _MP = True
except ImportError:
    _MP = False

from actions.screen_processor import _cv2_backend, _get_camera_index  # reuse existing camera helpers

_WINDOW_NAME = "PARKER — Magic Hands  (say 'stop magic' or press Q to close)"

# Per-hand fingertip landmark indices (MediaPipe Hands: thumb, index, middle, ring, pinky tips)
_TIP_IDS = [4, 8, 12, 16, 20]

# Bright, distinct colors per finger — BGR (OpenCV) order, close to the neon look in the reference clip
_FINGER_COLORS = [
    (255, 140, 0),    # thumb   — electric blue
    (0, 220, 255),    # index   — gold/yellow
    (255, 60, 220),   # middle  — magenta
    (120, 255, 60),   # ring    — green
    (255, 60, 60),    # pinky   — cyan-ish blue
]

_TRAIL_LEN = 18          # how many past fingertip positions to keep per finger, per hand
_TRAIL_MAX_AGE = 0.9     # seconds before a trail point fully fades out

_state = {
    "thread": None,
    "stop_event": None,
    "running": False,
}
_lock = threading.RLock()


def _draw_glow_line(img, p1, p2, color, thickness=2):
    """Draws a line with a soft additive glow by layering a few blurred-looking passes."""
    cv2.line(img, p1, p2, color, thickness + 4, cv2.LINE_AA)
    cv2.line(img, p1, p2, tuple(min(255, c + 60) for c in color), thickness, cv2.LINE_AA)


def _draw_glow_point(img, p, color, radius=4):
    cv2.circle(img, p, radius + 3, color, -1, cv2.LINE_AA)
    cv2.circle(img, p, radius, (255, 255, 255), -1, cv2.LINE_AA)


def _run(stop_event: threading.Event, player=None):
    if not _CV2 or not _MP:
        print("[MagicHands] ⚠️ opencv-python and/or mediapipe not installed. Run: pip install opencv-python mediapipe")
        return

    index = _get_camera_index()
    backend = _cv2_backend()
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        print("[MagicHands] ⚠️ Could not open webcam.")
        return

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )
    connections = mp_hands.HAND_CONNECTIONS

    # trails[hand_index][tip_id] = deque of (x, y, timestamp)
    trails = [
        {tip_id: deque(maxlen=_TRAIL_LEN) for tip_id in _TIP_IDS}
        for _ in range(2)
    ]

    prev_t = time.time()
    fps = 0.0

    try:
        cv2.namedWindow(_WINDOW_NAME, cv2.WINDOW_NORMAL)
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            now = time.time()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)

            overlay = frame.copy()
            hands_detected = 0
            gesture_text = "—"

            if result.multi_hand_landmarks:
                hands_detected = len(result.multi_hand_landmarks)
                for hi, hand_landmarks in enumerate(result.multi_hand_landmarks[:2]):
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark]

                    # Skeleton — glowing lines between joints
                    for a, b in connections:
                        _draw_glow_line(overlay, pts[a], pts[b], (255, 210, 60), 2)

                    # Joints
                    for p in pts:
                        cv2.circle(overlay, p, 3, (255, 255, 255), -1, cv2.LINE_AA)

                    # Fingertip magic trails
                    for fi, tip_id in enumerate(_TIP_IDS):
                        color = _FINGER_COLORS[fi]
                        trail = trails[hi][tip_id]
                        trail.append((*pts[tip_id], now))
                        # prune stale points
                        while trail and (now - trail[0][2]) > _TRAIL_MAX_AGE:
                            trail.popleft()
                        # draw fading trail (oldest = smallest & dimmest)
                        n = len(trail)
                        for i, (tx, ty, ts) in enumerate(trail):
                            age = (now - ts) / _TRAIL_MAX_AGE  # 0=new .. 1=old
                            fade = max(0.0, 1.0 - age)
                            r = max(1, int(6 * fade))
                            faded_color = tuple(int(c * fade) for c in color)
                            cv2.circle(overlay, (tx, ty), r, faded_color, -1, cv2.LINE_AA)
                        _draw_glow_point(overlay, pts[tip_id], color, radius=5)

                    # crude open/fist gesture: compare fingertip-to-wrist spread
                    wrist = pts[0]
                    spread = sum(
                        ((pts[t][0]-wrist[0])**2 + (pts[t][1]-wrist[1])**2) ** 0.5
                        for t in _TIP_IDS
                    ) / 5
                    gesture_text = "Open" if spread > 110 else "Fist"

            frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

            # HUD text (top-left) — mirrors the reference clip's info box
            hud_lines = [
                f"Hands Detected: {hands_detected}",
                f"FPS: {int(fps)}",
                f"Gesture: {gesture_text}",
            ]
            for i, line in enumerate(hud_lines):
                cv2.putText(frame, line, (14, 28 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, line, (14, 28 + i * 24), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 230, 255), 1, cv2.LINE_AA)

            cv2.imshow(_WINDOW_NAME, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            # Window closed via the [x] button
            try:
                if cv2.getWindowProperty(_WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break
    finally:
        cap.release()
        cv2.destroyWindow(_WINDOW_NAME) if _CV2 else None
        hands.close()
        with _lock:
            _state["running"] = False
        print("[MagicHands] Session ended, camera released.")


def start_magic_hands(player=None) -> str:
    if not _CV2 or not _MP:
        return "Magic hands needs opencv-python and mediapipe installed. Run: pip install opencv-python mediapipe"
    with _lock:
        if _state["running"]:
            return "Magic hands is already active, sir."
        stop_event = threading.Event()
        t = threading.Thread(target=_run, args=(stop_event, player), daemon=True)
        _state["thread"] = t
        _state["stop_event"] = stop_event
        _state["running"] = True
        t.start()
    return "Magic hands activated. Show your hands to the camera, sir."


def stop_magic_hands(player=None) -> str:
    with _lock:
        if not _state["running"] or not _state["stop_event"]:
            return "Magic hands isn't running, sir."
        _state["stop_event"].set()
        _state["running"] = False
    return "Magic hands deactivated."


def magic_hands(parameters: dict, response=None, player=None, session_memory=None, speak=None) -> str:
    p = parameters or {}
    action = (p.get("action") or "start").strip().lower()
    if action in ("stop", "close", "off", "end"):
        return stop_magic_hands(player)
    return start_magic_hands(player)
