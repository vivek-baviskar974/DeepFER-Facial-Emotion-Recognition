# DeepFER - Facial Emotion Recognition

This project looks at a face image and guesses the emotion. It knows 7 of them: angry, disgust, fear, happy, neutral, sad and surprise.

## Why this project

Apps that talk to people, like support desks or patient check-in screens, can't tell how a person feels. A model like this can give a human an early hint. It is only a hint, not a decision.

The goal was to build a 7-emotion classifier, compare a few models, test where it breaks and run it on a webcam.

## Data

The dataset has 35,887 grayscale face images of 48x48 pixels.

- I removed 160 images that had the same picture under different emotions.
- I removed 1,750 exact duplicates and 3 near copies.
- I used 27,503 images for training, 3,235 for validation and 3,236 for testing.

The classes are very uneven (7,042 happy images for training but only 376 disgust), so I used class weights.

## What I did

I explored the data with 15 charts and 3 statistical tests.

I trained a small CNN of my own first, then tried MobileNetV2 and EfficientNet-B0 with transfer learning.

## How well it works

| Model (validation data) | Accuracy | Macro F1 |
|---|---|---|
| My own CNN | 53.8% | 0.442 |
| MobileNetV2 | 65.4% | 0.606 |
| EfficientNet-B0 | 65.7% | 0.622 |
| MobileNetV2 + EfficientNet-B0, with mirrored images averaged | 68.1% | 0.652 |

I picked the last one as the final model, based on validation macro F1. On the test images it got 68.2% accuracy and 0.647 macro F1. I look at macro F1 because it gives rare emotions the same weight as common ones.

The webcam app uses only EfficientNet-B0, so don't expect the final model's score from it. On a T4 GPU the model takes about 9.5 ms per image.

One thing to know: I had used the same test images for an earlier version (60.2%) and made changes after that. The test score may be a little optimistic.

## Where it struggles

- Happy (recall 0.87) and surprise (0.75) are the easiest. Fear (0.47) and angry (0.57) are the hardest.
- Sad is often read as neutral.
- Strong noise, heavy blur, bad lighting or a covered mouth or eyes make it much worse.
- I have not measured how accurate it is on webcam faces.

## What is in this repo

- `DeepFER_Facial_Emotion_Recognition.ipynb` - the full notebook
- `app.py` - webcam demo
- `labels.json` - emotion names used by the app
- `requirements.txt` - packages for the app
- `results/` - CSV files from the training run

The dataset is in the `data-v1` release.

## Running the app

You need a webcam.

1. Download `app.py`, `labels.json` and `requirements.txt` into one folder.
2. Download `deepfer_model.keras` from the `model-v1` release and put it in the same folder.
3. Install the packages: `pip install -r requirements.txt`
4. Start it: `python app.py`

Press `q` to close it.

## What I would do next

- Add more data for disgust and fear.
- Add noise and blur during training.
- Test it across different groups of people and collect user feedback.
- Make the model smaller so it runs well on small devices.

This is a learning project. Please don't use it to make decisions about people, for example in hiring, health or monitoring.
