import cv2
import mediapipe as mp
import numpy as np
import easyocr

# ===============================
# INIT
# ===============================
reader = easyocr.Reader(['en'])

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

canvas = np.zeros((480, 640, 3), np.uint8)

draw_color = (255, 255, 255)

xp, yp = 0, 0
recognized_text = ""

# ===============================
# TOOLBAR
# ===============================
def draw_toolbar(frame):
    cv2.rectangle(frame, (0, 0), (640, 80), (50, 50, 50), -1)

    cv2.rectangle(frame, (10, 10), (110, 70), (255, 0, 0), -1)
    cv2.rectangle(frame, (120, 10), (220, 70), (0, 255, 0), -1)
    cv2.rectangle(frame, (230, 10), (330, 70), (0, 0, 255), -1)

    cv2.rectangle(frame, (340, 10), (440, 70), (0, 0, 0), -1)

    cv2.putText(frame, "CLEAR", (350, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (255, 255, 255), 2)

# ===============================
# OCR FUNCTION (HIGH ACCURACY)
# ===============================
def recognize_text(canvas):

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)

    # 🔥 Smooth + improve contrast
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    # 🔥 Strong binary
    _, thresh = cv2.threshold(gray, 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 🔥 Clean noise
    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

    # 🔥 Find drawing
    coords = np.column_stack(np.where(thresh > 0))

    if coords.size == 0:
        return "WRITE"

    x, y, w, h = cv2.boundingRect(coords)
    cropped = thresh[y:y+h, x:x+w]

    # 🔥 PERFECT CENTERING (KEY FOR ACCURACY)
    size = max(w, h) + 100
    square = np.zeros((size, size), np.uint8)

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    square[y_offset:y_offset+h, x_offset:x_offset+w] = cropped

    # 🔥 BIG IMAGE (VERY IMPORTANT)
    resized = cv2.resize(square, (600, 600))

    # 🔥 OCR STRICT MODE
    result = reader.readtext(resized,
                             detail=1,
                             allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ',
                             paragraph=False)

    text = ""

    for detection in result:
        if len(detection) >= 3:
            if detection[2] > 0.6:   # higher confidence
                text += detection[1]

    text = text.strip().upper()

    if text == "":
        text = "TRY AGAIN"

    # OCR WINDOW
    text_screen = np.zeros((300, 800, 3), np.uint8)

    cv2.putText(text_screen, text, (50, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                4)

    cv2.imshow("OCR TEXT OUTPUT", text_screen)
    cv2.waitKey(1)

    return text

# ===============================
# MAIN LOOP (UNCHANGED)
# ===============================
while True:

    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)

    draw_toolbar(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame,
                                   hand_landmarks,
                                   mp_hands.HAND_CONNECTIONS)

            h, w, _ = frame.shape

            x1 = int(hand_landmarks.landmark[8].x * w)
            y1 = int(hand_landmarks.landmark[8].y * h)

            x2 = int(hand_landmarks.landmark[12].x * w)
            y2 = int(hand_landmarks.landmark[12].y * h)

            index_tip = hand_landmarks.landmark[8]
            middle_tip = hand_landmarks.landmark[12]

            index_base = hand_landmarks.landmark[6]
            middle_base = hand_landmarks.landmark[10]

            index_up = index_tip.y < index_base.y
            middle_up = middle_tip.y < middle_base.y

            cv2.circle(frame, (x1, y1), 10, (0,255,0), -1)

            if index_up and middle_up:

                xp, yp = 0, 0

                if y1 < 80:

                    if 10 < x1 < 110:
                        draw_color = (255, 0, 0)

                    elif 120 < x1 < 220:
                        draw_color = (0, 255, 0)

                    elif 230 < x1 < 330:
                        draw_color = (0, 0, 255)

                    elif 340 < x1 < 440:
                        canvas = np.zeros((480, 640, 3), np.uint8)

            elif index_up and not middle_up:

                if xp == 0 and yp == 0:
                    xp, yp = x1, y1

                alpha = 0.5
                x1 = int(alpha * x1 + (1 - alpha) * xp)
                y1 = int(alpha * y1 + (1 - alpha) * yp)

                cv2.line(canvas, (xp, yp), (x1, y1),
                         draw_color, 20)

                xp, yp = x1, y1

            else:
                xp, yp = 0, 0

    cv2.putText(frame, recognized_text, (100,150),
                cv2.FONT_HERSHEY_SIMPLEX, 2,
                (255,255,255), 3)

    cv2.imshow("Gesture Whiteboard", frame)
    cv2.imshow("Drawing", canvas)

    key = cv2.waitKey(1)

    if key == ord('s'):
        recognized_text = recognize_text(canvas)
        print("Detected:", recognized_text)
        canvas = np.zeros((480,640,3), np.uint8)

    if key == ord('c'):
        canvas = np.zeros((480,640,3), np.uint8)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()