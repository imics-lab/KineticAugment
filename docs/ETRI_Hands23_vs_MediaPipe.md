# Hands and held objects on ETRI: Hands23 vs MediaPipe

Date: 2026-11-29. Data: the four clips of the official ETRI-Activity3D sample (`data/etri_activity3d/`,
1,761 frames, 1920×1080, people 1.5–3.5 m from the camera). No ground-truth labels: every number
below is a count from the detectors' own output. Quality judgements come from looking at frames in
the viewer (`demo/etri_viewer/`). Background research:
[`augmentation-evidence/reports/Object handling for ADL augmentation.md`](augmentation-evidence/reports/Object%20handling%20for%20ADL%20augmentation.md).

## Decision

**Hands23 replaces the MediaPipe object detector** as the source of hand and held-object information on
ETRI. The MediaPipe object detector (EfficientDet-Lite2, COCO 80 classes, tried in three crop
modes) and its code were removed. **MediaPipe Hands stays** as the source of the 21 hand landmarks
the classifier reads; Hands23 only gives boxes.

## What was compared

| | MediaPipe object detector | MediaPipe Hands (holistic) | Hands23 |
|---|---|---|---|
| Gives | Box + COCO class per object | 21 landmarks per hand | Hand box, side, contact state, grasp type; box of the object each hand touches, and a second object |
| Input used | Full frame, person crop, crop around each pose wrist | Full frame | Person crop (from the MediaPipe pose) |
| Model | EfficientDet-Lite2 (Apache 2.0) | MediaPipe 0.10.21 (Apache 2.0) | Faster R-CNN X-101 FPN on Detectron2; MIT code, Cheng, Shan & Fouhey, NeurIPS 2023 |
| Speed (Apple M5, CPU) | about 25 s per 143 frames for two passes | real time | 0.65–0.73 s per frame (1.39 s on clip 29) |
| Runs in | project venv | project venv | separate `.venv-hands23` (see `external/index.md`) |

## Results

### Finding hands

Share of frames with each hand found:

| Clip | Activity | MediaPipe Hands left / right | Hands23 left / right |
|---|---|---|---|
| 1 | Eating at a table, seated | 91% / 0% | 100% / 100% |
| 10 | Standing at a bathroom sink | 0% / 0% | 10% / 100% |
| 24 | Wiping the floor, kneeling | 0% / 0% | 56% / 72% |
| 29 | Hanging laundry on a rack | 5% / 8% | 57% / 68% |

Hands23 hand boxes against the MediaPipe pose wrists: of 2,493 Hands23 hands, 84% lie within half a
torso length of the pose wrist on the **same** side, 6% nearer the other wrist (side swapped), and 10%
far from both (false positives or a wrong pose). By clip: 100%, 91%, 53% and 98% same-side. Clip 24 is the weak one: a third of its
boxes are far from both wrists, and in the viewer several sit on her feet.

### Finding the held object

**MediaPipe object detector.** It found something near the hand, but rarely named it correctly. On the
person crop and the crop around each wrist it boxed far more objects at the hand than on the full
frame (clip 1: 3 frames full frame, 42 person crop, 80 hand crops), but the COCO classes do not
fit household objects: a fruit plate came back as "cake", "sandwich" or "apple", the floor cloth was
never found while her watch became "cell phone" and her leg "dog", a laundry cloth became "remote",
"cat" or "bird", and a clothes pile on the bed was a "teddy bear" on 374 of 680 frames.

**Hands23.** It ties each object to the hand touching it, which is what an augmentation needs:

| Clip | Frames with a held/touched object | Hand contact states (all hands) |
|---|---|---|
| 1 | 79% | none 165, object 29, "other person" 92 |
| 10 | 28% | none 388, object 66, "other person" 131 |
| 24 | 70% | none 253, object 462, "other person" 2 |
| 29 | 86% | none 62, object 841, "other person" 2 |

Seen in the viewer:

- Good: in clip 29 both hands and the pink cloth they hold are boxed while MediaPipe finds no hand. In
  clip 24 the hand on the floor cloth and the cloth itself are boxed. In clip 1 the right hand
  holding a fork is found where MediaPipe Hands never finds it.
- "Other person contact" is wrong in these single-person clips. It appears when a hand touches the
  person's own body or face (clip 1, frame 60: hand at the mouth while eating), and the "object" is
  then a box around the whole person. For eating and drinking this is still a usable hand-to-face
  signal, under the wrong name.
- Contact is sometimes wrong for a hand that clearly holds something (clip 1: fork hand marked "no
  contact").
- Object type is vague: most objects come back as "neither touched", i.e. neither a tool nor a
  container.
- Misses: some frames of clip 29 have no hands at all though both are visible at the rack (e.g. frame
  300).

## What this means for augmentation

- Hands23 answers **where the hands are and whether they are on something**, which is the input
  needed to keep contact intact when an augmentation moves the arm. It does not answer **what the
  object is**; take that from the action label or an open-vocabulary detector if it matters.
- It roughly doubles to triples hand coverage on ETRI, but it gives boxes, not the 21 landmarks the
  classifier reads. The next step to get landmarks is to rerun MediaPipe Hands on a crop around each
  Hands23 hand box (not done).
- Read "other person" as "touching a body, often one's own". Before trusting a contact window, filter
  boxes far from a pose wrist (the 10% above) and require contact over several frames.

## Limits of this comparison

Four clips, no labelled hands or contacts, so detection rates are counts, not accuracy. The person
crop that Hands23 runs on comes from the MediaPipe pose, so a wrong pose gives a wrong crop. The
Hands23 weights came from the authors' server, whose HTTPS certificate had expired; they were checked
to load in PyTorch's weights-only mode and their SHA-256 is recorded in `external/index.md`.

## Reproduce

```bash
.venv-hands23/bin/python scripts/run_hands23.py --stride 1   # writes data/etri_activity3d/hands23/
python scripts/export_etri_viewer.py
python3 -m http.server 8790 --directory demo/etri_viewer
```

The removed MediaPipe object detector script is not in the repo; its numbers above are from the run on
2026-11-29.
