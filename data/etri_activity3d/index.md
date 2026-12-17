# data/etri_activity3d/

ETRI-Activity3D (activities of daily living, Kinect v2, 1920×1080 RGB, 55 classes, 100 subjects, half of
them aged 64–88). Source: <https://ai4robot.github.io/etri-activity3d/>. Cite Jang et al., "ETRI-Activity3D:
A Large-Scale RGB-D Dataset for Robots to Recognize Daily Activities of the Elderly", IROS 2020. Nothing
here except this file is committed.

| Item | Description |
|---|---|
| `raw/ETRI-Activity3D_Sample.zip` | Official sample pack (91 MB, authors' Google Drive link on the project page) |
| `raw/sample/videos/` | Unzipped sample: four RGB clips `<n>_RGB.mp4` (29.97 fps) and their depth/skeleton renders `<n>_DS.mp4` |
| `raw/sample/dataset_stats.xlsx` | Dataset statistics sheet from the zip (Korean; renamed from `데이터셋통계(ETRI_행동인식).xlsx`) |
| `landmarks/` | `<n>_RGB_hands.npz` (`scripts/extract_hand_landmarks.py`'s `extract_all`) and `<n>_RGB_face.npz` (`scripts/extract_face_landmarks.py --output-dir`) for the four clips |
| `hands23/` | `<n>_RGB_hands23.json`: per-frame Hands23 hands (box, side, contact, grasp) and held-object boxes from `scripts/run_hands23.py` |
| `cache/` | `<n>_full.npz` full-body round-trip results from `scripts/run_etri_round_trip.py` (generated, not committed) |
| `report/` | `round_trip_report.md` and `.json` from the same script (generated, not committed) |
| `contact_labels/` | Hand-labelled contact windows `<n>_contact_labels.json` (owner-made, not committed) |
| `experiments/` | Generated outputs of `scripts/adl_objects/` (`objects/`, `depth/`, `body/`, `objects3d/`, `contact/`, `review/`: npz, `metrics.json`, review MP4s and JPEGs); not committed |
| `index.md` | This index |

Sample check (2026-11-25): pose found on 100% of frames in all four clips; hands found in two clips only
(1: right hand 0%, left 91%; 29: 5–8%); face 0% in every clip. People are 1.5–3.5 m from the camera and
faces carry a privacy mosaic.
