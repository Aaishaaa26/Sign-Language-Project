import cv2
import mediapipe as mp
import numpy as np

class HandDetector:
    def __init__(self, detection_confidence=0.6, tracking_confidence=0.6):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self.drawer = mp.solutions.drawing_utils
        self.last_landmarks = None
        self.last_handedness = None

    def get_features(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.hands.process(rgb)

        self.last_landmarks = None
        self.last_handedness = None

        if not result.multi_hand_landmarks:
            return None

        hand = result.multi_hand_landmarks[0]
        self.last_landmarks = hand.landmark

        if result.multi_handedness:
            self.last_handedness = result.multi_handedness[0].classification[0].label

        if draw:
            self.drawer.draw_landmarks(
                frame, hand, self.mp_hands.HAND_CONNECTIONS
            )

        points = np.array(
            [[p.x, p.y, p.z] for p in hand.landmark],
            dtype=np.float32
        )

        points -= points[0]
        scale = np.max(np.linalg.norm(points[:, :2], axis=1))
        if scale > 0:
            points /= scale

        return points.flatten()

    def get_finger_count(self):
        if self.last_landmarks is None:
            return None

        lm = self.last_landmarks
        count = 0

        # Index, middle, ring and little fingers.
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            if lm[tip].y < lm[pip].y:
                count += 1

        # Thumb direction depends on which hand is visible.
        thumb_tip = lm[4]
        thumb_ip = lm[3]
        if self.last_handedness == "Right":
            if thumb_tip.x < thumb_ip.x:
                count += 1
        elif self.last_handedness == "Left":
            if thumb_tip.x > thumb_ip.x:
                count += 1

        return count

    def close(self):
        self.hands.close()
