import cv2
import mediapipe as mp
import pygame
import random
import sys
import numpy as np


pygame.init()
screen_width, screen_height = 600, 400
game_window = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Gesture Controlled Snake Game")

clock = pygame.time.Clock()


snake_pos = [100, 50]
snake_body = [[100, 50], [90, 50], [80, 50]]
food_pos = [random.randrange(1, (screen_width // 10)) * 10,
            random.randrange(1, (screen_height // 10)) * 10]
food_spawn = True
direction = 'RIGHT'
change_to = direction
speed = 3 

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Functions
def show_score():
    font = pygame.font.SysFont('times new roman', 20)
    score_surface = font.render('Score : ' + str(len(snake_body) - 3), True, (255, 255, 255))
    game_window.blit(score_surface, (10, 10))

def game_over():
    font = pygame.font.SysFont('times new roman', 40)
    go_surface = font.render('GAME OVER', True, (255, 0, 0))
    game_window.blit(go_surface, (screen_width // 3, screen_height // 3))
    pygame.display.flip()
    pygame.time.wait(2000)
    pygame.quit()
    sys.exit()

x_diff, y_diff = 0, 0


# Main Loop
while True:
  
    success,img = cap.read()
    if success:
        img = cv2.flip(img, 1)  # Mirror effect
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb_img)

        direction_text = "NO HAND"

        if result.multi_hand_landmarks:
            for hand_landmarks in result.multi_hand_landmarks:
                mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                
                index_finger_tip = hand_landmarks.landmark[8]
                wrist = hand_landmarks.landmark[0]

               
                x_diff = index_finger_tip.x - wrist.x
                y_diff = index_finger_tip.y - wrist.y

                threshold = 0.12 

                if abs(x_diff) > abs(y_diff) and abs(x_diff) > threshold:
                    if x_diff > 0:
                        change_to = 'RIGHT'
                        direction_text = "RIGHT"
                    else:
                        change_to = 'LEFT'
                        direction_text = "LEFT"
                elif abs(y_diff) > abs(x_diff) and abs(y_diff) > threshold:
                    if y_diff < 0:
                        change_to = 'UP'
                        direction_text = "UP"
                    else:
                        change_to = 'DOWN'
                        direction_text = "DOWN"
                else:
                    direction_text = "STABLE"

        # Convert camera image to pygame surface
        img = cv2.resize(img, (150, 100))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_surface = pygame.surfarray.make_surface(np.rot90(img))

    # Handle Pygame Controls
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    if change_to == 'UP' and direction != 'DOWN':
        direction = 'UP'
    if change_to == 'DOWN' and direction != 'UP':
        direction = 'DOWN'
    if change_to == 'LEFT' and direction != 'RIGHT':
        direction = 'LEFT'
    if change_to == 'RIGHT' and direction != 'LEFT':
        direction = 'RIGHT'

    if direction == 'UP':
        snake_pos[1] -= 10
    if direction == 'DOWN':
        snake_pos[1] += 10
    if direction == 'LEFT':
        snake_pos[0] -= 10
    if direction == 'RIGHT':
        snake_pos[0] += 10

    # Snake growth
    snake_body.insert(0, list(snake_pos))
    if snake_pos == food_pos:
        food_spawn = False
    else:
        snake_body.pop()

    # Spawn food
    if not food_spawn:
        food_pos = [random.randrange(1, (screen_width // 10)) * 10,
                    random.randrange(1, (screen_height // 10)) * 10]
    food_spawn = True

    # Background
    game_window.fill((0, 0, 0))

   
    for pos in snake_body:
        pygame.draw.rect(game_window, (0, 255, 0), pygame.Rect(pos[0], pos[1], 10, 10))

    
    pygame.draw.rect(game_window, (255, 0, 0), pygame.Rect(food_pos[0], food_pos[1], 10, 10))

    # Display camera feed
    game_window.blit(img_surface, (screen_width - 160, 10))

    # Display detected direction
    font = pygame.font.SysFont('times new roman', 20)
    direction_surface = font.render('Gesture : ' + direction_text, True, (255, 255, 0))
    game_window.blit(direction_surface, (screen_width - 160, 120))

    # Show vector stability
    stability_surface = font.render(f"X:{x_diff:.2f}, Y:{y_diff:.2f}", True, (0, 255, 255))
    game_window.blit(stability_surface, (screen_width - 160, 150))

    # Game Over detection
    if snake_pos[0] < 0 or snake_pos[0] > screen_width - 10 or snake_pos[1] < 0 or snake_pos[1] > screen_height - 10:
        game_over()
    for block in snake_body[1:]:
        if snake_pos == block:
            game_over()

    show_score()
    pygame.display.update()
    clock.tick(speed)

cap.release()
cv2.destroyAllWindows()
