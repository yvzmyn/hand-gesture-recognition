# Real-time hand gesture recognition (classic computer vision)

Recognizes 5 hand gestures from a webcam using classic computer vision
(background subtraction, morphology, contours) and classic machine learning
(raw pixels / HOG + k-NN / SVM). No MediaPipe, YOLO or neural networks.

| Gesture | Label | Command |
|---|---|---|
| Closed fist | `fist` | pause |
| Index up | `one_finger` | select |
| Index + middle up | `two_fingers` | next |
| Open hand, fingers spread | `open_hand` | play |
| Thumb up | `thumbs_up` | validate |

The application is a **gesture-controlled image viewer**: each confirmed
gesture shows a reaction image from `memes/<gesture>/`. It also detects when
no hand is present ("Aucune main").

## Pipeline

```
Webcam -> ROI (300x300) -> grayscale + Gaussian blur -> absdiff with background
-> threshold -> opening + closing -> largest contour -> 64x64 silhouette
-> raw pixels (4096) or HOG (1764) -> k-NN or SVM -> majority vote (3/5) -> command
```

## Installation

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Setup tips

- Fixed camera, stable and plain background that contrasts with the hand.
- One hand only in the green box, wrist visible, as little forearm as possible.
- Always remove your hand from the box before pressing **b** (background).
- Everyone uses the **right hand** (the same hand as in the dataset).

## Usage

### 1. Test the segmentation
```bash
python preprocessing.py
```
`b` = background, `s` = screenshot of all processing steps, `q` = quit.
Parameters (threshold, kernel sizes, minimum area) are at the top of
`preprocessing.py`. **Freeze them before collecting the dataset.**

### 2. Collect the dataset
```bash
python collect_data.py --participant 1 --session 1
```
`b` = background, `1`–`5` = choose gesture, `SPACE` = start/stop recording,
`s` = screenshot, `q` = quit. At least 50 images per gesture per participant,
in at least 2 sessions. Vary position, distance and slightly the orientation.

```
dataset/participant_01/{fist,one_finger,two_fingers,open_hand,thumbs_up}/
dataset/participant_02/...
dataset/participant_03/...
```

### 3. Extract features
```bash
python features.py
```
Creates `features/features.npz` and `screenshots/hog_per_gesture.png`.

### 4. Train the 4 models
```bash
python train.py                 # M1-M4, final model = M4
python train.py --validate 2    # optional: validation on session 2 (train participants only)
```
Train = participants 01 + 02, test = participant 03.

### 5. Evaluate
```bash
python evaluate.py
```
Creates `results/results.md`, the confusion matrices and misclassified examples.

### 6. Real-time application
```bash
python app.py
```
Put a few images in `memes/<gesture>/` (optional, a placeholder is shown
otherwise). `b` = background, `s` = screenshot, `q` = quit.

## Files

| File | Role |
|---|---|
| `preprocessing.py` | Webcam, ROI, segmentation, morphology, contour, normalization |
| `collect_data.py` | Dataset collection |
| `features.py` | Raw pixels and HOG features |
| `train.py` | Training of M1–M4 |
| `evaluate.py` | Metrics, confusion matrices, inference time |
| `app.py` | Real-time recognition + meme viewer |


## Results (test participant 03, 534 images)

| Model | Accuracy | F1 (macro) | Time / image |
|---|---|---|---|
| M1 pixels + k-NN | 0.830 | 0.823 | 26.23 ms |
| M2 pixels + SVM | 0.912 | 0.911 | 4.44 ms |
| M3 HOG + k-NN | 0.925 | 0.924 | 2.61 ms |
| M4 HOG + SVM (final) | 0.968 | 0.967 | 1.33 ms |

## Dataset and models

Google Drive link: https://drive.google.com/drive/folders/1j9fCKwGID5f24tgbCsU3O1o9empYQvBu?usp=drive_link

## Authors

- Yassmine KHARBOUCH
- Israe MAKKOUR
- Ikram MIMOUNI
- Chaymae ZAOUCHI

## Organisation du travail

Le code a été centralisé sur un seul dépôt et un seul poste (celui de Kharbouch Yassmine),
afin de garder une seule version du dataset, des modèles et des paramètres de
prétraitement. C'est pour cela que les commits proviennent d'un seul compte.

Les images du dataset ont été collectées sur l'ordinateur de Mimouni Ikram, dont la
webcam donnait une segmentation plus nette, puis a été transmises.

Tous les membres ont participé à la collecte des images en tant que participants.
