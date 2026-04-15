from time import sleep
from typing import Optional
from .configs import *
from ..solvers.simple_solver import *
import matplotlib.pyplot as plt
import numpy as np
import copy
import cv2


# ---------------------------------------------------------------------------
# HSV colour ranges for each Rubik's face label.
# OpenCV uses H: 0-180, S: 0-255, V: 0-255
# ---------------------------------------------------------------------------
#
#  Each entry is:  face_label -> list of (H_lo, H_hi, S_lo, S_hi, V_lo, V_hi)
#  Multiple ranges per colour handle wrap-around (red) and ambiguities.
#
HSV_RANGES = {
    "U": [(0, 180, 0, 60, 160, 255)],          # White  – low saturation, high brightness
    "D": [(20, 38, 120, 255, 100, 255)],        # Yellow – narrow hue band
    "F": [(0, 12, 100, 255, 80, 255),           # Red    – lower hue wrap
          (165, 180, 100, 255, 80, 255)],       # Red    – upper hue wrap
    "B": [(12, 22, 120, 255, 80, 255)],         # Orange – between red and yellow
    "L": [(38, 90, 80, 255, 60, 255)],          # Green
    "R": [(90, 135, 80, 255, 60, 255)],         # Blue
}

# Display letter and BGR colour used for the live overlay box
LABEL_DISPLAY = {
    "U": ("W", (255, 255, 255)),
    "D": ("Y", (0, 230, 230)),
    "F": ("R", (0, 0, 220)),
    "B": ("O", (0, 140, 255)),
    "L": ("G", (0, 200, 0)),
    "R": ("B", (220, 80, 0)),
}

# Face scan order (matches the prompts shown to the user)
FACE_NAMES = [
    ("U", "Up   – White  centre"),
    ("F", "Front – Red    centre"),
    ("R", "Right – Blue   centre"),
    ("B", "Back  – Orange centre"),
    ("L", "Left  – Green  centre"),
    ("D", "Down  – Yellow centre"),
]

# Human-readable colour name for each face label
FACE_FULL_NAME = {
    "U": "White",
    "F": "Red",
    "R": "Blue",
    "B": "Orange",
    "L": "Green",
    "D": "Yellow",
}

# For each scanned face (in FACE_NAMES order) what should the camera see
# at the Top / Bottom / Left / Right edges of the face:
#   U: tilt top toward camera – Back(orange) is at top, Front(red) at bottom
#   F: face front straight on  – Up(white) at top, Down(yellow) at bottom
#   R: rotate right face toward camera – Up(white) at top, Front(red) on left
#   B: rotate back face toward camera  – Up(white) at top, Right(blue) on left (mirror)
#   L: rotate left face toward camera  – Up(white) at top, Back(orange) on left
#   D: tilt bottom toward camera – Front(red) at top, Back(orange) at bottom
FACE_ADJACENCY = [
    ("B", "F", "L", "R"),   # U
    ("U", "D", "L", "R"),   # F
    ("U", "D", "F", "B"),   # R
    ("U", "D", "R", "L"),   # B  (mirrored: R appears on left)
    ("U", "D", "B", "F"),   # L  (mirrored: B appears on left)
    ("F", "B", "L", "R"),   # D
]

ROTATION_HINT = [
    "Tilt TOP face toward camera",
    "Face camera with FRONT face",
    "Rotate cube: RIGHT face toward camera",
    "Rotate cube: BACK face toward camera",
    "Rotate cube: LEFT face toward camera",
    "Tilt BOTTOM face toward camera",
]

def classify_sticker_hsv(bgr_pixel: np.ndarray) -> Optional[str]:
    """
    Classify a single BGR pixel (or small-patch median) into one of the six
    Rubik's face labels (U, F, R, B, L, D) using fixed HSV thresholds.

    Returns the face label string, or None if no range matches.
    """
    # Convert single pixel to HSV
    pixel_uint8 = np.uint8([[bgr_pixel]])
    hsv = cv2.cvtColor(pixel_uint8, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(hsv[0]), int(hsv[1]), int(hsv[2])

    for label, ranges in HSV_RANGES.items():
        for (h_lo, h_hi, s_lo, s_hi, v_lo, v_hi) in ranges:
            if h_lo <= h <= h_hi and s_lo <= s <= s_hi and v_lo <= v <= v_hi:
                return label
    return None


def classify_colors(labels: list, center_bgrs: np.ndarray):
    """
    Validate and convert 54 already-classified sticker labels into face_values.

    Parameters
    ----------
    labels      : list of 54 face-label strings (e.g. 'U','F','R',...) in
                  capture order – these are taken directly from the live preview
                  so they are never re-classified from BGR.
    center_bgrs : np.ndarray shape (6, 3) of BGR values for the 6 centre stickers
                  (used only to build mean_colors for the 3-D visualiser).

    Returns
    -------
    face_values : np.ndarray of int, shape (54,)
    mean_colors : np.ndarray of float, shape (6,3) in RGB order
    or (None, None) on failure.
    """

    # ------------------------------------------------------------------ #
    # Validation: report unclassified stickers and count per face         #
    # ------------------------------------------------------------------ #
    unclassified = [i for i, l in enumerate(labels) if l is None]
    if unclassified:
        print(f"\t[WARN] {len(unclassified)} sticker(s) could not be classified: indices {unclassified}")
        print("\t       Try improving lighting or adjusting the cube position.")
        return None, None

    counts = {face: labels.count(face) for face in direction_names}
    bad_counts = {f: c for f, c in counts.items() if c != 9}
    if bad_counts:
        print(f"\t[WARN] Sticker count per face is wrong: {counts}")
        print("\t       Expected 9 of each. Check lighting or re-scan.")
        return None, None

    # ------------------------------------------------------------------ #
    # Cubie-consistency check: no cubie may have the same face label      #
    # appearing twice among its stickers.                                 #
    # Sticker layout: 6 faces × 9 stickers; face order = U F R B L D     #
    # Within each face, reading order is row-major TL→BR (same as grid). #
    # Edge pairs and corner triples reference sticker indices 0-53.       #
    # ------------------------------------------------------------------ #
    # Edge cubies: (face_a, pos_in_face, face_b, pos_in_face)
    # Indices of the 12 edges and 8 corners within the flat labels list:
    #   Face offsets: U=0, F=9, R=18, B=27, L=36, D=45
    #   Within a face (row-major 3x3): TL=0,TC=1,TR=2,ML=3,C=4,MR=5,BL=6,BC=7,BR=8
    FACE_OFF = {"U": 0, "F": 9, "R": 18, "B": 27, "L": 36, "D": 45}
    # Edge cubies: pairs of sticker indices that belong to the same cubie
    EDGE_PAIRS = [
        (FACE_OFF["U"]+7, FACE_OFF["F"]+1),  # U-F
        (FACE_OFF["U"]+5, FACE_OFF["R"]+1),  # U-R
        (FACE_OFF["U"]+1, FACE_OFF["B"]+1),  # U-B
        (FACE_OFF["U"]+3, FACE_OFF["L"]+1),  # U-L
        (FACE_OFF["F"]+5, FACE_OFF["R"]+3),  # F-R
        (FACE_OFF["R"]+5, FACE_OFF["B"]+3),  # R-B
        (FACE_OFF["B"]+5, FACE_OFF["L"]+3),  # B-L
        (FACE_OFF["L"]+5, FACE_OFF["F"]+3),  # L-F
        (FACE_OFF["D"]+1, FACE_OFF["F"]+7),  # D-F
        (FACE_OFF["D"]+5, FACE_OFF["R"]+7),  # D-R
        (FACE_OFF["D"]+7, FACE_OFF["B"]+7),  # D-B
        (FACE_OFF["D"]+3, FACE_OFF["L"]+7),  # D-L
    ]
    # Corner cubies: triples of sticker indices
    CORNER_TRIPLES = [
        (FACE_OFF["U"]+6, FACE_OFF["F"]+0, FACE_OFF["L"]+2),  # U-F-L
        (FACE_OFF["U"]+8, FACE_OFF["R"]+0, FACE_OFF["F"]+2),  # U-R-F
        (FACE_OFF["U"]+2, FACE_OFF["B"]+0, FACE_OFF["R"]+2),  # U-B-R
        (FACE_OFF["U"]+0, FACE_OFF["L"]+0, FACE_OFF["B"]+2),  # U-L-B
        (FACE_OFF["D"]+0, FACE_OFF["L"]+8, FACE_OFF["F"]+6),  # D-L-F
        (FACE_OFF["D"]+2, FACE_OFF["F"]+8, FACE_OFF["R"]+6),  # D-F-R
        (FACE_OFF["D"]+8, FACE_OFF["R"]+8, FACE_OFF["B"]+6),  # D-R-B
        (FACE_OFF["D"]+6, FACE_OFF["B"]+8, FACE_OFF["L"]+6),  # D-B-L
    ]

    cubie_errors = []
    for a, b in EDGE_PAIRS:
        if labels[a] == labels[b]:
            cubie_errors.append(f"Edge stickers {a}&{b} both classified as '{labels[a]}'")
    for a, b, c in CORNER_TRIPLES:
        sticker_labels = [labels[a], labels[b], labels[c]]
        if len(set(sticker_labels)) < 3:
            cubie_errors.append(f"Corner stickers {a},{b},{c} have duplicate labels {sticker_labels}")

    if cubie_errors:
        print(f"\t[WARN] Physically impossible cube state detected ({len(cubie_errors)} cubie error(s)):")
        for err in cubie_errors:
            print(f"\t       • {err}")
        print("\t       The cube colours were mis-classified – try re-scanning.")
        return None, None

    print(f"\tColour counts per face: {counts}  ✓")
    print("\tCubie consistency check passed  ✓")
    print("\tHSV classification complete.")

    # Convert face labels to integer indices (matching direction_names order)
    face_values = np.array([direction_names.index(l) for l in labels], dtype=int)

    # centre_bgrs already holds the 6 centre-sticker BGR values captured at scan time.
    # Convert BGR → RGB for vpython.
    mean_colors = center_bgrs[:, ::-1].copy()   # BGR → RGB

    return face_values, mean_colors


class CubeCapture:
    """
    Capture a physical Rubik's cube state via webcam.

    The user is guided to present each of the 6 faces to the camera.
    Live HSV colour detection is overlaid on the preview so the user
    can confirm readings before pressing SPACE to record each face.
    """

    SAMPLE_RADIUS = 15          # px radius for the median patch per sticker

    def __init__(self, video_capture=0, debug=False):
        self.n_video_capture = video_capture
        self.debug = debug
        self.mean_colors = None
        self._face_counter = 0

        # Default grid positions – recalculated dynamically in record_faces()
        w, h = 640, 480
        self.pos = self._make_grid(w, h)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def capture_cube(self):
        """
        Full pipeline: open camera → guide user → validate → return cube dict.
        """
        print("Taking pictures and getting colours …")
        all_labels, center_bgrs = self.record_faces()

        if self.debug:
            self._plot_3d_scatter(center_bgrs)

        print("Validating captured colours …")
        face_values, mean_colors = classify_colors(all_labels, center_bgrs)
        if face_values is None:
            print("\n[ERROR] Colour validation failed.")
            print("        Tips:")
            print("          • Use diffuse, even lighting (avoid direct sunlight or spotlights)")
            print("          • Keep the cube fully inside the green box")
            print("          • Press 'C' after any bad capture to redo that face")
            exit(1)

        self.mean_colors = mean_colors
        return self.get_cube_dict(face_values)

    def get_cube_dict(self, values):
        """Map face_values array to a cube dictionary the solver can use."""
        from .util import assign_values
        c = copy.deepcopy(solved_cube_dict)
        return assign_values(c, values)

    # ------------------------------------------------------------------
    # Camera / capture methods
    # ------------------------------------------------------------------

    def record_faces(self):
        """
        Open the webcam and prompt the user to present each face.

        Returns
        -------
        all_labels  : flat list of 54 label strings (6 faces × 9 stickers),
                      taken directly from the live overlay – no re-classification.
        center_bgrs : np.ndarray shape (6, 3) – BGR of each face's centre sticker.
        """
        cap = cv2.VideoCapture(self.n_video_capture)
        if not cap.isOpened():
            print("[ERROR] Could not open webcam.")
            exit(1)

        face_idx = 0           # which face we are waiting to capture
        saved_labels = []      # list of lists: one 9-element list per captured face
        saved_center_bgrs = [] # BGR of the centre sticker for each captured face
        flash_msg = ""         # temporary status message shown on screen
        flash_frames = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                print("[ERROR] Failed to read from webcam.")
                break

            h_frame, w_frame, _ = frame.shape
            display = frame.copy()

            # ---------------------------------------------------------- #
            # Compute grid geometry                                        #
            # ---------------------------------------------------------- #
            box_size = 300
            sx = w_frame // 2 - box_size // 2
            sy = h_frame // 2 - box_size // 2
            step = box_size // 3
            self.pos = self._make_grid_coords(sx, sy, box_size)

            # ---------------------------------------------------------- #
            # Live sticker colour detection & overlay                     #
            # ---------------------------------------------------------- #
            live_labels = []
            for (px, py) in self.pos:
                bgr_median = self._sample_patch(frame, px, py)
                label = classify_sticker_hsv(bgr_median)
                live_labels.append(label)

            self._draw_grid(display, sx, sy, box_size, step, live_labels)
            self._draw_face_guide(display, face_idx)

            # ---------------------------------------------------------- #
            # HUD text                                                     #
            # ---------------------------------------------------------- #
            if face_idx < 6:
                face_label, face_desc = FACE_NAMES[face_idx]
                cv2.putText(display,
                            f"Face {face_idx + 1}/6 – {face_desc}",
                            (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

            cv2.putText(display,
                        "SPACE = capture | Q = quit | C = redo last face",
                        (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

            progress = "".join(
                [f"[{FACE_NAMES[i][0]}]" if i < len(saved_labels) else "[ ]" for i in range(6)]
            )
            cv2.putText(display, progress, (20, h_frame - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

            if flash_frames > 0:
                cv2.putText(display, flash_msg, (20, 130),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                flash_frames -= 1

            cv2.imshow("Cube Solver – Colour Capture", display)

            # ---------------------------------------------------------- #
            # Key handling                                                 #
            # ---------------------------------------------------------- #
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break

            elif key == ord('c') and len(saved_labels) > 0:
                # Redo the last captured face
                saved_labels.pop()
                saved_center_bgrs.pop()
                face_idx -= 1
                flash_msg = f"Last face removed – re-scan face {face_idx + 1}."
                flash_frames = 60

            elif key == ord(' ') and face_idx < 6:
                unclassified = sum(1 for l in live_labels if l is None)
                if unclassified > 1:
                    flash_msg = f"! {unclassified} sticker(s) undetected – adjust position."
                    flash_frames = 90
                else:
                    # ── KEY FIX ──────────────────────────────────────────
                    # Save the live_labels that are already shown as correct
                    # on screen. Do NOT re-sample or re-classify.
                    saved_labels.append(list(live_labels))

                    # Also save the centre sticker BGR for mean_colors later.
                    cx, cy = self.pos[4]  # index 4 = centre of 3×3 grid
                    saved_center_bgrs.append(self._sample_patch(frame, cx, cy))

                    print(f"\tFace {face_idx + 1}/6 ({FACE_NAMES[face_idx][0]}) captured: "
                          f"{[l for l in live_labels]}")
                    face_idx += 1
                    flash_msg = f"Face {face_idx}/6 captured ✓"
                    flash_frames = 60

                    if face_idx == 6:
                        print("\nAll 6 faces captured – processing …")
                        break

        cap.release()
        cv2.destroyAllWindows()

        if len(saved_labels) < 6:
            print("Capture cancelled or incomplete.")
            exit(1)

        # Flatten 6 × 9 into 54 labels
        all_labels = [label for face in saved_labels for label in face]
        center_bgrs = np.array(saved_center_bgrs, dtype=float)
        return all_labels, center_bgrs

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _make_grid(self, w: int, h: int) -> np.ndarray:
        box_size = 300
        sx = w // 2 - box_size // 2
        sy = h // 2 - box_size // 2
        return self._make_grid_coords(sx, sy, box_size)

    @staticmethod
    def _make_grid_coords(sx: int, sy: int, box_size: int) -> np.ndarray:
        """Return (9, 2) array of (x, y) sample-point centres in reading order."""
        step = box_size // 3
        return np.array([
            [sx + step // 2 + c * step, sy + step // 2 + r * step]
            for r in range(3) for c in range(3)
        ])

    def _sample_patch(self, frame: np.ndarray, px: int, py: int) -> np.ndarray:
        """Return the median BGR of a patch centred at (px, py)."""
        r = self.SAMPLE_RADIUS
        y_min = max(0, py - r)
        y_max = min(frame.shape[0], py + r + 1)
        x_min = max(0, px - r)
        x_max = min(frame.shape[1], px + r + 1)
        patch = frame[y_min:y_max, x_min:x_max]
        return np.median(patch, axis=(0, 1))


    def _draw_face_guide(self, display: np.ndarray, face_idx: int) -> None:
        """
        Draw a compass-style orientation guide in the top-right corner.
        Shows which colour should be at the top/bottom/left/right of the
        camera frame for the current face being scanned, plus a rotation hint.

        Compass layout (camera-view perspective):

                      [ top  face ]
            [left]    [SCAN FACE ]    [right]
                      [bottom    ]
        """
        if face_idx >= 6:
            return

        top_f, bot_f, left_f, right_f = FACE_ADJACENCY[face_idx]
        cur_f = FACE_NAMES[face_idx][0]
        hint = ROTATION_HINT[face_idx]

        cell = 40          # side length of each coloured face square (px)
        gap = 6            # gap between squares (px)
        pad = 10           # panel internal padding

        panel_w = cell * 3 + gap * 2 + pad * 2
        panel_h = cell * 3 + gap * 2 + pad * 2 + 40  # +40 for title + hint rows

        h_frame, w_frame = display.shape[:2]
        panel_x = w_frame - panel_w - 12   # top-right anchor
        panel_y = 12

        # ── Semi-transparent dark background ──────────────────────────── #
        overlay = display.copy()
        cv2.rectangle(overlay,
                      (panel_x - 2, panel_y - 2),
                      (panel_x + panel_w, panel_y + panel_h),
                      (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.70, display, 0.30, 0, display)
        cv2.rectangle(display,
                      (panel_x - 2, panel_y - 2),
                      (panel_x + panel_w, panel_y + panel_h),
                      (80, 80, 80), 1)   # thin border

        # ── Title ─────────────────────────────────────────────────────── #
        cv2.putText(display, "How to hold cube:",
                    (panel_x + pad, panel_y + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # ── Compass grid origin ───────────────────────────────────────── #
        # Centre of the 3-column / 3-row compass block
        compass_cx = panel_x + panel_w // 2   # x of centre column left edge offset below
        compass_top = panel_y + 28            # y where the top cell starts

        # column x positions (left edges)
        col_l = compass_cx - cell - gap - cell   # left column
        col_c = compass_cx - cell // 2           # centre column
        col_r = compass_cx + cell // 2 + gap     # right column

        # row y positions (top edges)
        row_t = compass_top                      # top row
        row_m = compass_top + cell + gap         # middle row
        row_b = compass_top + (cell + gap) * 2  # bottom row

        def draw_cell(x: int, y: int, face_lbl: str, is_current: bool = False) -> None:
            """Draw one coloured square with letter + colour-name label below."""
            _, bgr = LABEL_DISPLAY[face_lbl]
            # Draw the square
            cv2.rectangle(display, (x, y), (x + cell, y + cell), bgr, -1)
            # Bright border for the current face, subtle for adjacents
            border_col = (0, 255, 0) if is_current else (60, 60, 60)
            border_thick = 2 if is_current else 1
            cv2.rectangle(display, (x, y), (x + cell, y + cell),
                          border_col, border_thick)
            # Single letter in the centre of the square
            letter, _ = LABEL_DISPLAY[face_lbl]
            text_col = (0, 0, 0) if face_lbl in ("U", "D") else (255, 255, 255)
            cv2.putText(display, letter,
                        (x + cell // 2 - 7, y + cell // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_col, 2)
            # Colour name below the cell (small)
            full = FACE_FULL_NAME[face_lbl]
            cv2.putText(display, full,
                        (x, y + cell + 11),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (180, 180, 180), 1)

        # TOP position helper arrow
        arrow_col = (80, 200, 255)
        mid_x = col_c + cell // 2
        # up arrow above top cell
        cv2.arrowedLine(display,
                        (mid_x, row_t - 4), (mid_x, row_t - 14),
                        arrow_col, 1, tipLength=0.4)
        # down arrow below bottom cell
        cv2.arrowedLine(display,
                        (mid_x, row_b + cell + 4), (mid_x, row_b + cell + 14),
                        arrow_col, 1, tipLength=0.4)
        # left arrow
        mid_y = row_m + cell // 2
        cv2.arrowedLine(display,
                        (col_l - 4, mid_y), (col_l - 14, mid_y),
                        arrow_col, 1, tipLength=0.4)
        # right arrow
        cv2.arrowedLine(display,
                        (col_r + cell + 4, mid_y), (col_r + cell + 14, mid_y),
                        arrow_col, 1, tipLength=0.4)

        # ── Draw the 5 cells of the compass ───────────────────────────── #
        draw_cell(col_c, row_t, top_f)    # top
        draw_cell(col_c, row_m, cur_f, is_current=True)   # centre (scanning this)
        draw_cell(col_c, row_b, bot_f)   # bottom
        draw_cell(col_l, row_m, left_f)  # left
        draw_cell(col_r, row_m, right_f) # right

        # ── Camera-perspective edge direction labels ────────────────────  #
        lbl_col = (100, 220, 255)
        cv2.putText(display, "top of camera",
                    (col_c - 10, row_t - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, lbl_col, 1)
        cv2.putText(display, "bottom",
                    (col_c + 2, row_b + cell + 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, lbl_col, 1)
        cv2.putText(display, "left",
                    (col_l - 24, mid_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, lbl_col, 1)
        cv2.putText(display, "right",
                    (col_r + cell + 16, mid_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, lbl_col, 1)

        # ── Rotation hint at panel bottom ──────────────────────────────── #
        cv2.putText(display, hint,
                    (panel_x + 2, panel_y + panel_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (80, 255, 120), 1)

    def _draw_grid(self, display: np.ndarray, sx: int, sy: int,
                   box_size: int, step: int, labels: list) -> None:
        """Draw the 3×3 grid, coloured boxes, and detected label letters."""
        # Outer bounding box
        cv2.rectangle(display, (sx, sy), (sx + box_size, sy + box_size),
                      (0, 255, 0), 2)

        # Grid lines
        for i in range(1, 3):
            cv2.line(display,
                     (sx, sy + i * step), (sx + box_size, sy + i * step),
                     (255, 255, 255), 1)
            cv2.line(display,
                     (sx + i * step, sy), (sx + i * step, sy + box_size),
                     (255, 255, 255), 1)

        # Per-sticker colour box + label
        for idx, ((px, py), label) in enumerate(zip(self.pos, labels)):
            r = self.SAMPLE_RADIUS
            x1, y1 = px - r, py - r
            x2, y2 = px + r, py + r

            if label is not None:
                letter, bgr = LABEL_DISPLAY[label]
                cv2.rectangle(display, (x1, y1), (x2, y2), bgr, -1)   # filled
                # Dark text on light colours, white on dark
                text_bgr = (0, 0, 0) if label in ("U", "D") else (255, 255, 255)
                cv2.putText(display, letter,
                            (x1 + 4, y2 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_bgr, 2)
            else:
                # Unknown – red dashed box
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(display, "?",
                            (x1 + 4, y2 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    def _plot_3d_scatter(self, center_bgrs: np.ndarray) -> None:
        """Debug: 3D scatter plot of the 6 centre sticker colours."""
        rgb = center_bgrs.copy()
        rgb = rgb[:, ::-1]   # BGR → RGB for matplotlib
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        ax.scatter(rgb[:, 0], rgb[:, 1], rgb[:, 2],
                   s=300, c=rgb / 255)
        ax.set_xlabel("R")
        ax.set_ylabel("G")
        ax.set_zlabel("B")
        plt.title("Centre sticker colours (debug)")
        plt.show()