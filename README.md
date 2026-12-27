# Driver Drowsiness and Microsleep Detection

A webcam system that sounds an alarm about one second after a driver's eyes close, and warns when their eyelids show a drowsy pattern. It calibrates to each driver and runs on a laptop CPU at about 14 ms per frame.

It was tested on people it had never seen, with no threshold tuned on them:

| 23 strangers, ~10 min per session (UTA-RLDD) | This system | Version 1 rule (EAR < 0.20 for 0.5 s) |
|---|---|---|
| Drowsy sessions that triggered the alarm | **16 of 22 (73%)** | 20 of 22 (91%) |
| Alert sessions with a false alarm | **2 of 23 (9%)** | 12 of 23 (52%) |
| False alarms per hour while alert | **1.5** | 42.7 |

With this few people the uncertainty is wide: the 95% intervals are 52–87% for detection and 2–27% for false alarms.

![Eye openness over one minute, with the old and new thresholds](reports/figures/timeline.png)

## Try it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_demo.py                          # webcam, with sound
python run_demo.py --save-profile me.json   # keep your calibration
python run_demo.py --profile me.json        # skip calibration next time
```

Sit as if driving and look ahead for the first 60 seconds while it learns your normal eye opening. Press `Q` to quit.

## How it works

```
camera -> MediaPipe landmarks -> eye, mouth and head signals -> per-driver calibration
       -> eye-closure timer, PERCLOS, yawns, head drop, face lost -> alert level + reason
```

| Level | Trigger |
|---|---|
| CRITICAL | Eyes closed for 1 s or more, or the face disappears while the eyes are closed |
| DANGER | A microsleep in the last 60 s, PERCLOS of 30% or more, or head down for 2 s |
| WARNING | Three long blinks in 60 s, PERCLOS of 15% or more, a yawn, or the driver not visible |

"Closed" means the eye is open less than 40% of that driver's own normal. PERCLOS is the share of the last 60 seconds spent with eyes closed. All timing uses real seconds, so a slow webcam does not change the result.

## What the experiments showed

**1. A shared eye threshold confuses looking down with sleeping.** On 40 minutes of awake computer users with frame-by-frame human labels (Eyeblink8), the version 1 rule raised 72 alarms. The calibrated rule raised one, on someone laughing. For spotting fully closed eyes, F1 rose from 0.42 to 0.84, choosing the threshold without the video being scored.

**2. One second of video is not enough to see drowsiness.** The same LSTM scored an AUC of 0.62 when shown 1 second and 0.75 when shown 60 seconds (60 people, tested on unseen people). Performance kept rising up to 4 minutes.

![AUC rises from 0.65 at 5 seconds to 0.80 at 240 seconds](reports/figures/window_length.png)

**3. Measuring well mattered more than modelling.** PERCLOS was computed on the same 22 people and the same videos with two landmark extractors. This project's extractor gave an AUC of 0.77. A public set of pre-extracted features gave 0.47, no better than chance, because it had smoothed away most eye closures. A logistic regression trained on the public features and run on this extractor scored 0.32.

**4. Machine learning did not earn its place.** On those 22 people the best model selected by nested cross-validation scored 0.04 AUC *below* PERCLOS alone (95% interval −0.10 to +0.02). The demo therefore ships without a model. `src/training/train.py` exports one only if it beats PERCLOS on unseen people.

**5. A common calibration shortcut inflates scores.** Calibrating each person on their *alert* video lifted alert-vs-drowsy AUC to 0.90. Taking the baseline from a third recording instead dropped it to 0.76. Part of the 0.90 comes from recognising the same recording rather than the same state, so it is not used as a result here.

## Limitations

- Nobody was driving. UTA-RLDD was filmed indoors, and it has no night driving, sunglasses, vibration or infrared camera.
- Only 23 of the 60 people have been processed with this project's extractor so far, because Google Drive limits daily downloads. They are the ones with the smallest video files, not a random sample.
- Drowsiness labels in UTA-RLDD are self-reported.
- For 6 of 22 drowsy people the alarm stayed silent, because no eye closure lasted long enough to trigger it. This system catches microsleeps better than early fatigue.
- Telling three states apart (alert, low-vigilant, drowsy) reached only 49% of videos, below the 65% reported by the dataset's authors.
- This is a student research project, not a safety device.

## Reproduce

```bash
python scripts/download_data.py                # Eyeblink8 and the public features
python scripts/extract_rldd.py                 # 60 people, streamed from the authors' Drive; resumable
python scripts/eval_eyeblink8.py --extract     # eye closure vs human labels
python scripts/eval_alerts.py                  # the results table above
python scripts/run_experiments.py              # findings 2 to 5
python scripts/make_figures.py
python -m pytest tests -q
```

Every number above comes from a JSON file in `reports/`.

```
src/config.py               every threshold, in one place
src/feature_extraction/     landmarks, eye/mouth/head geometry, 60 s window features
src/detection/              calibration, eye-closure timer, PERCLOS, alert logic, sound
src/inference/              the pipeline and the video/webcam loop
src/training/               data loading, person-level splits, gated model export
scripts/                    data, evaluation, experiments, figures
```

## Data and credits

- UTA-RLDD: R. Ghoddoosian, M. Galib, V. Athitsos, *A Realistic Dataset and Baseline Temporal Model for Early Drowsiness Detection*, CVPR Workshops 2019. [Paper](https://arxiv.org/abs/1904.07312), [data](https://sites.google.com/view/utarldd/home)
- Eyeblink8: A. Fogelton, W. Benesova, *Eye blink detection based on motion vectors analysis*, CVIU 2016. [Data](https://www.blinkingmatters.com/research), GPL-3.0
- Public UTA-RLDD features: A. Karash, [fl-drowsiness-rldd](https://github.com/abdullahkarash/fl-drowsiness-rldd)
- Eye aspect ratio: T. Soukupova, J. Cech, *Real-Time Eye Blink Detection using Facial Landmarks*, 2016

An estimated 17.6% of fatal crashes in the United States in 2017–2021 involved a drowsy driver ([AAA Foundation, 2024](https://aaafoundation.org/wp-content/uploads/2024/03/202304-AAAFTS-Drowsy-Driving-Countermeasures.pdf)).
