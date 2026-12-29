<div align="center">

# JalDrishti Rig

<h3>A tray, a toy car and a webcam that measure a flood.</h3>

<p>A table-top flood model that reads water depth, checks it against a rainfall forecast and raises the alarm.</p>

<p>
<img src="https://img.shields.io/badge/Smart_India_Hackathon-2026-1e1e1e?style=flat-square" alt="Smart India Hackathon 2026">
<img src="https://img.shields.io/badge/Python-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/OpenCV-5c3ee8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV">
<img src="https://img.shields.io/badge/Streamlit-ff4b4b?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/tests-6_passing-2ea44f?style=flat-square" alt="6 tests passing">
<img src="https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square" alt="MIT license">
</p>

<p><img src="docs/images/preview.gif" width="80%" alt="Water rises in the tray and the reading goes from Dry to Wheel-deep"></p>

<sub>
<a href="#what-it-does">What it does</a> &nbsp;·&nbsp;
<a href="#screenshots">Screenshots</a> &nbsp;·&nbsp;
<a href="#how-it-works">How it works</a> &nbsp;·&nbsp;
<a href="#run-it">Run it</a> &nbsp;·&nbsp;
<a href="#test">Test</a>
</sub>

</div>

<br>


<sub>The preview is the detector running on the synthetic test video in this repository.</sub>

## What it does

This is the physical demo for **JalDrishti**, our Smart India Hackathon 2026 project on urban flood nowcasting (problem
statement SIH26085). A webcam watches a tray with a road, a striped kerb and a toy car while someone pours water in.

- **Reads the depth** from the waterline, using the kerb as the ruler. No printed scale is needed.
- **Classifies it** as Dry, Ankle, Knee or Wheel-deep.
- **Combines it with a forecast** based on rainfall and drainage.
- **Recommends an action** and logs the alert.

It uses OpenCV and NumPy, with no deep learning and no internet connection.

## Screenshots

| Knee-deep: deploy the pump | Wheel-deep: close the road |
|---|---|
| ![Dashboard at 31 cm: knee-deep, deploy drainage pump](docs/images/knee.webp) | ![Dashboard at 64 cm: wheel-deep, close road](docs/images/wheel-deep.webp) |
| **Dry: the camera corrects the forecast** | |
| ![Dashboard at 0 cm: ankle-deep was predicted, dry was observed](docs/images/dry.webp) | |

## How it works

![The webcam reading becomes centimetres and a class, then is fused with the rainfall forecast to raise an alert](docs/images/how-it-works.svg)

| Class | Real depth | Action |
|---|---|---|
| **Dry** | under 2 cm | monitor |
| **Ankle** | 2 to 15 cm | pre-alert, prepare pumps |
| **Knee** | 15 to 60 cm | deploy pump, advise caution |
| **Wheel-deep** | over 60 cm | close road, divert traffic |

There are three ways to find the waterline:

| Mode | Use it when | How |
|---|---|---|
| **edge** (default) | side view, any water | finds a full-width horizontal edge with water below it; medians stop the car from faking one |
| **tint** | the water has blue food coloring | walks up from the floor while the rows are blue |
| **ref** | untinted water, camera looking down | compares each frame with a photo of the empty tray |

A confident camera reading overrides the forecast. If the camera sees far less water than predicted, the forecast comes down
one step, and if the reading is unreliable the forecast stays.

## Run it

```bash
git clone https://github.com/aryanpatel142006/jaldrishti-rig.git
cd jaldrishti-rig
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py              # dashboard
python run_cv.py --source 0       # or a plain OpenCV window; 0 is the webcam
```

**No hardware?** Enter `samples/rig_test.mp4` as the source in the dashboard and switch on **Live**.

**Calibrate once** with the camera fixed. In the OpenCV window, click the road and then the top of the kerb; in the
dashboard, drag the two lines to match. The settings are saved to `config.json`.

<details>
<summary>Keys in the OpenCV window</summary>

| Key | Does |
|---|---|
| click twice | calibrate |
| `r` | capture the empty-tray reference |
| `m` | switch detection mode |
| `[` `]` | rainfall down or up |
| `d` | change drainage |
| `s` | save a snapshot |
| `q` | quit |

</details>

`requirements.txt` installs the headless OpenCV build, which has no windows. For `run_cv.py`, install `opencv-python` instead.

## Test

```bash
python -m pytest -q tests             # classes, depth in all three modes, forecast, fusion
python tools/make_test_video.py       # rebuild the test video
```

## Project structure

```
jaldrishti-rig/
├── rig/core.py     detector, calibration, forecast and fusion
├── app.py          Streamlit dashboard
├── run_cv.py       OpenCV window
├── tests/          6 tests on synthetic frames
├── samples/        test video and its true depths
└── tools/          test video generator
```

To estimate depth in real street photos, see [jaldepth](https://github.com/aryanpatel142006/jaldepth).

Built by Team JalDrishti, BVM Engineering College. MIT licence.
