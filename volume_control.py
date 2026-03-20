import cv2
import mediapipe as mp
import numpy as np

from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume


# Get speaker device
devices = AudioUtilities.GetSpeakers()

# Activate volume interface
interface = devices.Activate(
    IAudioEndpointVolume._iid_,
    CLSCTX_ALL,
    None
)

volume = cast(interface, POINTER(IAudioEndpointVolume))

# Get volume range
volRange = volume.GetVolumeRange()
minVol = volRange[0]
maxVol = volRange[1]


# Mediapipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=1)


# Webcam
cap = cv2.VideoCapture(0)


while True:

    success, frame = cap.read()
    frame = cv2.flip(frame, 1)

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

            thumb = hand_landmarks.landmark[4]
            index = hand_landmarks.landmark[8]

            x1, y1 = int(thumb.x*w), int(thumb.y*h)
            x2, y2 = int(index.x*w), int(index.y*h)

            cv2.circle(frame,(x1,y1),10,(255,0,0),cv2.FILLED)
            cv2.circle(frame,(x2,y2),10,(255,0,0),cv2.FILLED)

            cv2.line(frame,(x1,y1),(x2,y2),(0,255,0),3)

            length = np.hypot(x2-x1, y2-y1)

            vol = np.interp(length,[20,200],[minVol,maxVol])

            volume.SetMasterVolumeLevel(vol,None)

            volPercent = np.interp(length,[20,200],[0,100])

            cv2.putText(
                frame,
                f'Volume: {int(volPercent)}%',
                (40,80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255,255,255),
                3
            )

    cv2.imshow("Volume Controller", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
