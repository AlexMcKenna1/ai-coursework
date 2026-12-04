"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

File to implement task 8, playing the Hinger game with hand signs.
On the human's turn a hand pose is read from a stored image or a webcam snapshot,
passed through MediaPipe and the same preprocessing used for training, then the
best classifier from task 7 (MLP) predicts the ASL letter that is played as the move.

@author: <B07> (100475742, 100174060, 100464504, 100481021)
@date:   04/12/2026
"""

import os
import random
import cv2
import math
import mediapipe as mp
import joblib
import pandas as pd
from task5_extract_landmarks import extract_features, MODEL_FILE
from a1_state import State
from a2_agent import Agent
from a3_game import is_legal, move_points, board_empty
# import csv  # only needed for the preprocessing check at the bottom of this file


# constant values
BEST_MODEL_FILE = "best_model.joblib"
IMAGE_FOLDER = "Images"
SNAPSHOT_FILE = "snapshot.jpg"
# mirror the webcam photo so it matches the training photos
FLIP_SNAPSHOT = True
WINDOW_NAME = "Sign your move - ENTER to snap, ESC to cancel"
# predictions less sure than this ask the player to sign again
MIN_CONFIDENCE = 0.60

# loaded once when the game starts, then kept in memory for every turn
LANDMARKER = None
MODEL = None
COLUMNS = None


def create_landmarker():
    """Function to create the MediaPipe hand landmarker, using the same settings as task 5.
    Returns the landmarker object."""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_FILE),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def preprocess(landmarks):
    """Function to turn the 63 raw landmark values for one hand into the 72 features used in training.
    Follows the same steps as data_preprocessing.py and feature_engineering.py, in the same order.
    Returns a list of 72 values."""

    # move the hand so the wrist (point 0) is at (0, 0, 0)
    wrist_x, wrist_y, wrist_z = landmarks[0], landmarks[1], landmarks[2]
    moved = []
    for point in range(21):
        moved.append(landmarks[point * 3] - wrist_x)
        moved.append(landmarks[point * 3 + 1] - wrist_y)
        moved.append(landmarks[point * 3 + 2] - wrist_z)

    # normalise size using the wrist to point 9 distance (point 9 is at positions 27, 28, 29)
    hand_size = math.sqrt(moved[27] ** 2 + moved[28] ** 2 + moved[29] ** 2)
    normalised = [value / hand_size for value in moved]

    def point(number):
        """Function to return the (x, y, z) values of one landmark"""
        return normalised[number * 3: number * 3 + 3]

    def distance(a, b):
        """Function to return the straight-line distance between two landmarks"""
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)

    # distance from the thumb tip (4) to each other fingertip
    extra = []
    for tip in [8, 12, 16, 20]:
        extra.append(distance(point(tip), point(4)))
    # distance from the wrist (0) to each fingertip
    for tip in [4, 8, 12, 16, 20]:
        extra.append(distance(point(tip), point(0)))

    return normalised + extra


def clear_typed_keys():
    """Function to throw away stray key presses so they don't answer the next question.
    Only works on Windows, does nothing elsewhere."""
    try:
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getch()
    except ImportError:
        pass


def save_square(frame):
    """Function to crop the middle square of a webcam frame and resize it to 256x256,
    the same as the training photos. Returns the path of the saved snapshot."""

    # flip left-right, like a mirror
    if FLIP_SNAPSHOT:
        frame = cv2.flip(frame, 1)

    # biggest square that fits, centred in the frame
    height, width = frame.shape[:2]
    side = min(height, width)
    top = (height - side) // 2
    left = (width - side) // 2
    square = frame[top:top + side, left:left + side]
    square = cv2.resize(square, (256, 256))
    cv2.imwrite(SNAPSHOT_FILE, square)
    return SNAPSHOT_FILE


def take_snapshot():
    """Function to open the webcam and take a photo when ENTER or SPACE is pressed (ESC cancels).
    Returns the path of the snapshot, or None if no photo was taken."""

    # CAP_DSHOW opens the webcam faster on Windows
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not camera.isOpened():
        print("Couldn't open the webcam.")
        return None

    print("Webcam open: hold your sign, press ENTER or SPACE to take the photo (ESC to cancel)")
    path = None
    # keep the video window in front of the terminal
    cv2.namedWindow(WINDOW_NAME)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)
    while True:
        # show the latest frame from the webcam
        ok, frame = camera.read()
        if not ok:
            print("Couldn't read from the webcam.")
            break
        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF

        # 13 = ENTER, 32 = SPACE, 27 = ESC
        if key in (13, 32):
            path = save_square(frame)
            break
        if key == 27:
            break

    # switch the webcam off, close the window and ignore any extra key presses
    camera.release()
    cv2.destroyAllWindows()
    clear_typed_keys()
    return path


def random_image_for(letter):
    """Function to pick a random stored photo of the passed letter from Images/<letter>.
    Returns the photo's path, or None if there isn't one."""
    folder = os.path.join(IMAGE_FOLDER, letter)
    if not os.path.isdir(folder):
        return None
    photos = [f for f in os.listdir(folder) if f.lower().endswith(".jpg")]
    if not photos:
        return None
    return os.path.join(folder, random.choice(photos))


def get_image():
    """Function to ask the human for a picture: a letter (random stored photo of it),
    an image file name, or ENTER for the webcam. Returns an image path, or None."""
    choice = input("Type a letter (A-Z), an image file name, or just press ENTER to use the webcam: ").strip()

    # just pressed ENTER: use the webcam
    if choice == "":
        return take_snapshot()

    # a single letter: use a random stored photo of it
    if len(choice) == 1 and choice.isalpha():
        path = random_image_for(choice.upper())
        if path is None:
            print("No photos found for letter", choice.upper())
            return None
        print("Randomly selected image:", path)
        return path

    # otherwise treat it as a file name
    if not os.path.isfile(choice):
        print("Can't find that file:", choice)
        return None

    return choice


def load_everything():
    """Function to load MediaPipe and the best trained model once, before the game loop.
    Task 7 saved the model as {"model": ..., "feature_columns": [...]}."""
    global LANDMARKER, MODEL, COLUMNS
    LANDMARKER = create_landmarker()
    saved = joblib.load(BEST_MODEL_FILE)
    MODEL = saved["model"]
    COLUMNS = saved["feature_columns"]
    print("Model loaded:", type(MODEL[-1]).__name__)


def predict_letter(features):
    """Function to predict the ASL letter from the 63 MediaPipe values of one hand.
    Returns the letter and how sure the model is (0 to 1)."""

    # same 72 features, in the same column order as training
    row = pd.DataFrame([preprocess(features)], columns=COLUMNS)
    # one probability per letter, keep the most likely
    chances = MODEL.predict_proba(row)[0]
    best = chances.argmax()
    return str(MODEL.classes_[best]), float(chances[best])


def get_move(player, state):
    """Function to get the next move. Agents choose as normal; the human signs their move,
    which is read by the classifier and confirmed before it is played. Returns a letter."""
    if player is not None:
        return player.next_move(state)

    # keep asking until there is a move the human is happy with
    while True:
        path = get_image()
        if path is None:
            print("No picture, let's try again.")
            continue

        # task 5 gives 63 zeros when no hand is found
        features = extract_features(LANDMARKER, path)
        if features == [0.0] * 63:
            print("I couldn't see a hand. Try again with your hand clearly in view.")
            continue

        letter, sure = predict_letter(features)
        print(f"I read: {letter} ({sure:.0%} sure)")

        # too unsure, so don't offer the move
        if sure < MIN_CONFIDENCE:
            print("I'm not sure enough about that one. Please sign again.")
            continue

        # Z means you lose, and an empty square is illegal, so warn before confirming
        if letter == "Z":
            answer = input("Z ends the game and you LOSE. Are you sure? (y/n): ").strip().lower()
        else:
            if not is_legal(state, letter):
                print(f"Careful: {letter} has no counters, so playing it means you lose.")
            answer = input(f"Play {letter}? (y/n): ").strip().lower()

        if answer == "y":
            return letter
        print("OK, sign again.")


def play(state, agentA, agentB):
    """Function to run a full game, based on a3_game.play but with human moves from hand signs.
    Returns (winner name, winner score), or None for a draw."""

    # copy so the original board isn't changed
    state = State(state.grid)
    players = [agentA, agentB]
    names = ["Human" if p is None else p.name for p in players]
    scores = [100, 100]
    turn = 0

    while not board_empty(state):
        print()
        print(state)
        print(f"{names[turn]}'s turn | scores: {names[0]} {scores[0]}, {names[1]} {scores[1]}")
        letter = get_move(players[turn], state)
        print(names[turn], "plays", letter)

        # Z loses immediately
        if letter == "Z":
            winner = 1 - turn
            print(names[turn], "played Z and loses!", names[winner], "wins.")
            return (names[winner], scores[winner])

        # illegal move (e.g. signing an empty square) also loses
        if not is_legal(state, letter):
            winner = 1 - turn
            print(names[turn], "played an illegal move and loses!", names[winner], "wins.")
            return (names[winner], scores[winner])

        # score the move, make it, then swap players
        scores[turn] += move_points(state, letter)
        state.move(letter)
        turn = 1 - turn

    print()
    print(state)
    print("Final scores:", names[0], scores[0], "|", names[1], scores[1])
    if scores[0] > scores[1]:
        print(names[0], "wins!")
        return (names[0], scores[0])
    if scores[1] > scores[0]:
        print(names[1], "wins!")
        return (names[1], scores[1])
    print("It's a draw!")
    return None


# preprocessing check (tester)
# Proves preprocess() gives the same 72 features as task 6's features.csv for every hand.
# Result when run: 1,019 hands checked, biggest difference 2.2e-16 (identical).
# To run it: uncomment "import csv" at the top, uncomment this function,
# then call check_preprocess_matches() instead of the game below.
#
# def check_preprocess_matches():
#     """Function to check preprocess() against features.csv and print the biggest difference"""
#     raw_rows = list(csv.reader(open("hand_landmarks.csv")))[1:]
#     feature_rows = list(csv.reader(open("features.csv")))
#     header = feature_rows[0]
#     feature_rows = feature_rows[1:]
#     feature_cols = [i for i, name in enumerate(header) if name not in ("label", "label_num")]
#
#     # rebuild the same rows task 6 kept: skip no-hand rows (all zeros) and duplicates
#     seen = set()
#     kept = []
#     for row in raw_rows:
#         values = [float(v) for v in row[:63]]
#         if all(v == 0 for v in values) or tuple(row) in seen:
#             continue
#         seen.add(tuple(row))
#         kept.append(values)
#
#     # compare every feature of every hand
#     biggest_diff = 0
#     for raw, expected in zip(kept, feature_rows):
#         mine = preprocess(raw)
#         theirs = [float(expected[i]) for i in feature_cols]
#         for a, b in zip(mine, theirs):
#             biggest_diff = max(biggest_diff, abs(a - b))
#
#     print("Hands checked:", len(kept), "| features per hand:", len(feature_cols))
#     print("Biggest difference:", biggest_diff)


if __name__ == "__main__":
    # model and MediaPipe loaded once, before the game starts
    load_everything()

    start_state = State([[1, 1, 0, 0, 1],
                         [1, 1, 0, 0, 0],
                         [0, 0, 1, 1, 1],
                         [0, 0, 0, 1, 1],
                         [0, 0, 0, 0, 1]])
    # None = human (signing), Agent = our AI
    play(start_state, None, Agent("B07"))
