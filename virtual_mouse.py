import cv2
import mediapipe as mp
import pyautogui

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

screen_width, screen_height = pyautogui.size()

while True:
    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            index_finger = hand_landmarks.landmark[8]
            thumb = hand_landmarks.landmark[4]

            frame_height, frame_width, _ = frame.shape

            x = int(index_finger.x * frame_width)
            y = int(index_finger.y * frame_height)

            screen_x = screen_width / frame_width * x
            screen_y = screen_height / frame_height * y

            pyautogui.moveTo(screen_x, screen_y)

            thumb_x = int(thumb.x * frame_width)
            thumb_y = int(thumb.y * frame_height)

            if abs(thumb_x - x) < 20 and abs(thumb_y - y) < 20:
                pyautogui.click()

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
