import os
import json
import copy
import uuid
import numpy as np
from flask import Flask, render_template, request, jsonify, session, redirect, url_for

from rubiks_core.cubes.cube_capture import classify_sticker_hsv, classify_colors, FACE_NAMES
from rubiks_core.cubes.cube import Cube
from rubiks_core.cubes.util import direction_names, solved_cube_dict, assign_values
from rubiks_core.solvers.simple_solver_2 import SimpleSolver2

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "rubiks-flask-secret-2024")

# Server-side store for solution payloads (avoids cookie-size limits)
_store: dict = {}


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    """Capture page – live webcam colour detection."""
    session.clear()
    session["faces"] = []
    session["center_bgrs"] = []
    return render_template("capture.html", face_names=FACE_NAMES)


@app.route("/solution")
def solution():
    """Solution animation page."""
    sid = session.get("sid")
    data = _store.get(sid)
    if not data:
        return redirect(url_for("index"))
    return render_template(
        "solution.html",
        solution_json=json.dumps(data["solution"]),
        face_colors_json=json.dumps(data["face_colors"]),
        all_labels_json=json.dumps(data["all_labels"]),
    )


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------

@app.route("/classify_pixels", methods=["POST"])
def classify_pixels():
    """
    Receive 9 sampled pixel colours from the browser canvas,
    classify each into a face label (U/F/R/B/L/D) and return.

    Request JSON: { pixels: [{r, g, b}, ...] }  (9 items)
    Response JSON: { labels: [str|null, ...] }
    """
    data = request.get_json(force=True)
    pixels = data.get("pixels", [])
    labels = []
    for p in pixels:
        # Browser canvas returns sRGB (0-255); convert RGB → BGR for OpenCV
        bgr = np.array([p["b"], p["g"], p["r"]], dtype=np.float32)
        label = classify_sticker_hsv(bgr)
        labels.append(label)
    return jsonify({"labels": labels})


@app.route("/save_face", methods=["POST"])
def save_face():
    """
    Save the just-captured face's labels and centre-sticker colour.

    Request JSON: { labels: [str, ...],  center: {r, g, b} }
    Response JSON: { count: int }
    """
    data = request.get_json(force=True)
    labels = data["labels"]          # 9 label strings
    center = data["center"]          # {r, g, b}

    faces = session.get("faces", [])
    center_bgrs = session.get("center_bgrs", [])

    faces.append(labels)
    # Store as BGR (to match classify_colors expectation)
    center_bgrs.append([center["b"], center["g"], center["r"]])

    session["faces"] = faces
    session["center_bgrs"] = center_bgrs
    return jsonify({"count": len(faces)})


@app.route("/redo_face", methods=["POST"])
def redo_face():
    """Remove the last captured face so the user can re-scan it."""
    faces = session.get("faces", [])
    center_bgrs = session.get("center_bgrs", [])
    if faces:
        faces.pop()
        center_bgrs.pop()
    session["faces"] = faces
    session["center_bgrs"] = center_bgrs
    return jsonify({"count": len(faces)})


@app.route("/solve", methods=["POST"])
def solve():
    """
    Validate all 54 sticker labels, run the solver, store result.
    Response JSON: { ok: true, move_count: int }  or  { error: str }
    """
    faces = session.get("faces", [])
    center_bgrs_raw = session.get("center_bgrs", [])

    if len(faces) != 6:
        return jsonify({"error": f"Need exactly 6 faces captured (have {len(faces)})."}), 400

    all_labels = [lbl for face in faces for lbl in face]   # flat 54-element list
    center_bgrs = np.array(center_bgrs_raw, dtype=float)   # (6, 3) BGR

    # Validate colour counts and cubie consistency, get integer face_values
    face_values, mean_colors = classify_colors(all_labels, center_bgrs)
    if face_values is None:
        return jsonify({
            "error": (
                "Colour validation failed. "
                "Please re-scan the cube with better lighting "
                "and make sure each face has exactly 9 stickers visible."
            )
        }), 400

    # Build cube dict and solve
    cube_dict = assign_values(copy.deepcopy(solved_cube_dict), face_values)
    cube = Cube(cube_dict)

    if cube.is_solved():
        return jsonify({"error": "The cube is already solved!"}), 400

    solver = SimpleSolver2(cube)
    try:
        solution = solver.solve()
    except RuntimeError as e:
        return jsonify({"error": f"Solver failed: {e}. Try re-scanning the cube."}), 500

    # Serialise solution: list of [move_string, n]
    solution_list = [[move, n] for move, n in solution]

    # Build hex colour map: face_label → [r, g, b]
    # mean_colors is already RGB (convert was done in classify_colors)
    face_colors = {
        face: [int(mean_colors[i][0]), int(mean_colors[i][1]), int(mean_colors[i][2])]
        for i, face in enumerate(direction_names)
    }

    # Store in server-side dict keyed by session id
    sid = session.get("sid") or str(uuid.uuid4())
    session["sid"] = sid
    _store[sid] = {
        "solution": solution_list,
        "face_colors": face_colors,
        "all_labels": all_labels,
    }

    return jsonify({"ok": True, "move_count": len(solution_list)})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, port=5000)
