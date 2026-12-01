# Rubik's Cube Solver (MVProject)

A computer-vision Rubik's Cube scanner and solver with both a **Flask + Three.js web application** and a **desktop OpenCV + VPython runner**.

## Features

- **Live Webcam Cube Scanning**: Samples a 3×3 grid over the camera feed and classifies sticker colors in HSV space (`U` White, `F` Red, `R` Blue, `B` Orange, `L` Green, `D` Yellow).
- **State Validation & Solving**: Validates all 54 stickers and cubie consistency before solving with `SimpleSolver2` (which eliminates whole-cube rotations into standard face turns).
- **3D Solution Visualization**:
  - **Web App (`app.py`)**: Interactive Three.js 3D cube animation on `/solution` with step-by-step playback.
  - **Desktop (`main.py`)**: Real-time VPython 3D animation via `Cube3D`.

## Project Structure

```text
MVProject/
├── app.py                     # Flask web application (webcam capture + Three.js solution)
├── main.py                    # Desktop CLI runner (OpenCV capture + VPython 3D animation)
├── mvp.py                     # Early OpenCV prototype
├── detect3x3.ipynb            # Jupyter notebook for 3×3 detection experiments
├── requirements.txt           # Core Python dependencies
├── rubiks_core/
│   ├── cubes/                 # Cube model, HSV capture/validation, VPython 3D renderer, configs
│   ├── solvers/               # Cube solver implementations (SimpleSolver, SimpleSolver2)
│   └── saved_positions/       # Saved position data and helper script
├── static/
│   ├── css/style.css          # Web UI styles
│   └── js/rubiks_three.js     # Three.js 3D cube & animation controller
└── templates/
    ├── capture.html           # Webcam capture page
    └── solution.html          # 3D solution viewer page
```

## Setup

1. **Create and activate a virtual environment** (recommended):

   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies**:

   ```bash
   pip install -r requirements.txt
   ```

   If you are running the web app (`app.py`) or desktop runner (`main.py`), also ensure `flask` and `tqdm` are installed:

   ```bash
   pip install flask tqdm
   ```

## Usage

### 1. Web Application (Recommended)

Start the Flask server:

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser and allow webcam access.

1. Scan all 6 faces in order: **Up (White) → Front (Red) → Right (Blue) → Back (Orange) → Left (Green) → Down (Yellow)**.
2. Use **Redo** if a face was misread.
3. Click **Solve** to compute the solution and view the interactive 3D step-by-step animation.

### 2. Desktop Runner (OpenCV + VPython)

```bash
python main.py
```

Follow the on-screen OpenCV camera prompts to scan each face, then watch the solution animate in the VPython 3D window.

## Tips for Accurate Scanning

- Use even, bright lighting and avoid harsh glare on glossy stickers.
- Center the cube face inside the 3×3 overlay grid before capturing.
- Keep the cube orientation consistent as you rotate between faces.
