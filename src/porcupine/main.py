import mediapipe as mp
import cv2
import time
from . import constants

def main():
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2
    )

    connections = mp.tasks.vision.HandLandmarksConnections

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)


    with HandLandmarker.create_from_options(options) as landmarker:
        while cap.isOpened():
            ret, frame = cap.read()
            h, w, _ = frame.shape

            if not ret:
                print("frame dropped")
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            timestamp_ms = int(time.monotonic() * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            print(
                f"Frame: {mp_image.width}x{mp_image.height} | "
                f"Hands: {len(result.hand_landmarks)}"
            )

            if result.handedness:
                for handedness, hand in zip(result.handedness, result.hand_landmarks):
                    if handedness[0].score < constants.HAND_DETECTION_CUTOFF:
                        continue
                    
                    positions = []

                    for i, landmark in enumerate(hand):
                        x = int(landmark.x * w)
                        y = int(landmark.y * h)
                        positions.append((x, y))
                        label = "Right" if handedness[0].category_name == "Left" else "Left"

                        if i == 0:
                            cv2.putText(frame, label, (x + 5, y + 5), cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

                    for connection in connections.HAND_CONNECTIONS:
                        cv2.line(frame, positions[connection.start], positions[connection.end], (0, 0, 127), 3)

                    for position in positions:
                        cv2.circle(frame, position, 5, (0, 255, 255), -1)

            cv2.imshow("lol", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()  


if __name__ == "__main__":
    main()
