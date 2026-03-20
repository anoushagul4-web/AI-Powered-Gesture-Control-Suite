import cv2
import mediapipe as mp
import pygame

pygame.init()

width, height = 800, 600
screen = pygame.display.set_mode((width, height))

pygame.display.set_caption("Gesture Controlled Pong")

ball_x, ball_y = width//2, height//2
ball_dx, ball_dy = 5,5

paddle_x = 50
paddle_y = height//2
paddle_width = 20
paddle_height = 120

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)

cap = cv2.VideoCapture(0)

running = True

while running:

    ret, frame = cap.read()
    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            index = hand_landmarks.landmark[8]

            h, w, _ = frame.shape

            hand_y = int(index.y * height)

            paddle_y = hand_y

    ball_x += ball_dx
    ball_y += ball_dy

    if ball_y <= 0 or ball_y >= height:
        ball_dy *= -1

    if (ball_x <= paddle_x + paddle_width and
        paddle_y < ball_y < paddle_y + paddle_height):

        ball_dx *= -1

    screen.fill((0,0,0))

    pygame.draw.rect(screen,(255,255,255),
                     (paddle_x,paddle_y,paddle_width,paddle_height))

    pygame.draw.circle(screen,(255,255,255),(ball_x,ball_y),10)

    pygame.display.update()

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

cap.release()
pygame.quit()
