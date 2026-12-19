# Samvadini

A private, browser-based **ASL fingerspelling communication prototype**. It tracks one hand with MediaPipe, classifies 24 static alphabet handshapes, and lets users compose, edit, show, copy, and speak text. A practice prompt supplies a random letter. Camera frames and messages remain on the device.

To communicate, the user can start the camera, hold a sign until its letter is added, move their hand out of frame, then sign the next letter. They can also type, use quick phrases, and correct the text. **Show to someone** opens a large, high-contrast message view; **Speak aloud** uses the device's speech engine. Automatic letter capture can be turned off for manual control.

Users can save up to six personal phrase shortcuts on their own device. These are text shortcuts, **not** recognized ASL signs. Recognizing words or phrases requires a separate labeled video dataset and evaluation across different signers, lighting, and camera angles. The current still-frame classifier cannot do that reliably.

The **Improve recognition** panel lets a user capture local landmark examples for R, G, N, and U. Very close matches can override the general classifier. Samples remain in browser storage and can be cleared. This is personalized tuning, not a tested improvement for every signer. R and U are visually similar, so calibrating both and reviewing results is especially important. The guided J/Z check records about two seconds of landmarks and compares fingertip paths with simple curve and zigzag templates; no video is stored. It is experimental and will show a suggestion only when movement and handshape checks pass. J and Z also have manual buttons beside the text editor for a reliable fallback.

**Scope:** This does not translate ASL sentences. J and Z use motion, so they are not classified by the static handshape model. The optional guided motion check has only synthetic path tests, not signer validation. This is a prototype for communication and practice, not a replacement for Deaf-led ASL education or an accessibility service.

## Run locally

Requires Node.js 20.19+ or 22.12+.

```bash
npm ci
npm run dev
```

Open the local URL shown by Vite. Camera access works on localhost or HTTPS. `npm run build` creates the deployable `dist/` directory; `npm run preview` serves it locally.

## Model and evaluation

The classifier is a 63 → 96 → 64 → 24 neural network trained using scikit-learn. Inputs are 21 MediaPipe landmarks, each with x/y/z coordinates, centered at the wrist and divided by maximum wrist-to-landmark distance. The model is exported to `public/models/classifier.json`, and the browser runs its forward pass locally. Hand detection uses the [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/web_js) model, stored in `public/models/hand_landmarker.task`.

Training data:

- [ASL Alphabet Hand Landmarks](https://www.kaggle.com/datasets/borisgraudt/asl-alphabet-hand-landmarks) by Boris Graudt, CC0, 10,508 samples across 26 classes.
- [Sign Language Landmarks](https://www.kaggle.com/datasets/jaisuryaprabu/sign-language-landmarks) by Jaisurya Prabu, Apache 2.0, 2,203 samples across 26 classes.
- [ASL Static and Dynamic Gesture Landmarks](https://www.kaggle.com/datasets/utsav2407/asl-static-and-dynamic-gesture-landmarks) by Utsav, Apache 2.0, 100 static samples per class plus J/Z sequence examples. The static samples are used for the classifier; the J/Z sequence data does not preserve hand translation, so it is not used for the guided motion check.

J and Z were excluded from static training because a still landmark frame cannot represent their movement. Data for the remaining 24 classes was split 80/20 within each source using stratification and random seed 42. Training examples were mirrored horizontally. The Jaisurya training split has few N examples, so those training rows were repeated; held-out rows were never repeated or used for training. The held-out scores in `model_metrics.json` are **99.95%** for 1,941 Boris samples, **96.22%** for 370 Jaisurya samples, and **100%** for 480 Utsav samples. The Utsav dataset contains sequential frames, and frame-level splits can place near-duplicates on both sides. These scores do **not** measure unseen-signer or live-camera performance. Before the new source was added, the old model scored only **62.6%** on its static samples, including **18% R** and **0% G**. The new model covers this source, but that is not proof of real-world accuracy.

To reproduce training, install Python dependencies and download the dataset archives separately:

```bash
python -m pip install -r requirements.txt
python training_pipeline.py --boris path/to/boris.zip --jai path/to/jai.zip --utsav path/to/utsav.zip
```

The original desktop webcam flow is available after training with `python live_inference.py`; press Q to quit. The web app uses the exported JSON model and needs no Python server.

## Design and privacy

- Camera permission is requested only after clicking **Start camera**.
- Hand detection and classification run in the browser; no frames or composed text are uploaded.
- The camera tracks are stopped when the user clicks **Stop camera** or leaves the page.
- There is a visible status, error messages, keyboard controls, and reduced-motion support.

The browser model and WASM are served locally with the app. Fonts are loaded from Google Fonts; the app still works with system fonts if unavailable.

## Deployment

Deploy the `dist/` output as a static site. Vercel can build directly from this repository using `npm run build` and output directory `dist`. HTTPS is required for camera access outside localhost.
