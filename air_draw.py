import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

canvas = np.zeros((480,640,3), np.uint8)

color = (255,0,0)

prev_x, prev_y = 0,0

while True:

    success, frame = cap.read()

    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, _ = frame.shape

            index = hand_landmarks.landmark[8]

            x = int(index.x * w)
            y = int(index.y * h)

            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas,(prev_x,prev_y),(x,y),color,5)

            prev_x, prev_y = x, y

    frame = cv2.add(frame, canvas)

    cv2.imshow("Air Drawing", frame)

    key = cv2.waitKey(1)

    if key == ord('r'):
        color = (0,0,255)

    if key == ord('g'):
        color = (0,255,0)

    if key == ord('b'):
        color = (255,0,0)

    if key == ord('c'):
        canvas = np.zeros((480,640,3), np.uint8)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
