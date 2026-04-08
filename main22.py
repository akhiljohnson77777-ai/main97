import cv2, mediapipe as mp, numpy as np, time
import pyautogui

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
draw = mp.solutions.drawing_utils

tipIds = [4, 8, 12, 16, 20]

SCROLL_DELAY = 0.15
last_scroll = 0

pTime = 0

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    h, w = img.shape[:2]

    results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    gesture = "None"
    hand_label = ""

    if results.multi_hand_landmarks and results.multi_handedness:
        for i, handLms in enumerate(results.multi_hand_landmarks):
            hand_label = results.multi_handedness[i].classification[0].label

            draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            lm = handLms.landmark
            lmList = [(int(lm[j].x * w), int(lm[j].y * h)) for j in range(21)]

            fingers = []

            if lmList[tipIds[0]][0] > lmList[tipIds[0]-1][0]:
                fingers.append(1)
            else:
                fingers.append(0)

            for j in range(1, 5):
                if lmList[tipIds[j]][1] < lmList[tipIds[j]-2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            totalFingers = sum(fingers)

            x1, y1 = lmList[4]
            x2, y2 = lmList[8]

            dist = np.hypot(x2 - x1, y2 - y1)
            dist = np.clip(dist, 30, 250)

            SCROLL_SPEED = int(np.interp(dist, [30, 250], [5, 40]))

            current_time = time.time()

            if totalFingers == 5:
                gesture = "Scroll Up"
                if current_time - last_scroll > SCROLL_DELAY:
                    pyautogui.scroll(SCROLL_SPEED)
                    last_scroll = current_time

            elif totalFingers == 0:
                gesture = "Scroll Down"
                if current_time - last_scroll > SCROLL_DELAY:
                    pyautogui.scroll(-SCROLL_SPEED)
                    last_scroll = current_time

            xs = [pt[0] for pt in lmList]
            ys = [pt[1] for pt in lmList]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)

            cv2.rectangle(img, (x_min-20, y_min-20), (x_max+20, y_max+20), (0,255,0), 2)

            cv2.circle(img, (x1, y1), 8, (255,0,255), cv2.FILLED)
            cv2.circle(img, (x2, y2), 8, (255,0,255), cv2.FILLED)
            cv2.line(img, (x1,y1), (x2,y2), (255,0,255), 2)

    cTime = time.time()
    fps = int(1/(cTime - pTime)) if (cTime - pTime) != 0 else 0
    pTime = cTime

    cv2.putText(img, f'Gesture: {gesture}', (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(img, f'Hand: {hand_label}', (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)

    cv2.putText(img, f'FPS: {fps}', (10, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)

    cv2.imshow("Gesture Scroll Control", img)

    if cv2.waitKey(1) & 0xFF in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()