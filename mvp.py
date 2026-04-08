import cv2
import numpy as np
from rubiks_core.cubes.cube import Cube
from rubiks_core.solvers.simple_solver_2 import SimpleSolver2
from rubiks_core.cubes.util import solved_cube_dict
import copy


cap = cv2.VideoCapture(0)

faces = []
face_names = ["U", "R", "F", "D", "L", "B"]
current_face = 0


def classify(h, s, v):
    # Corresponds to colors in rubiks_core/cubes/configs.py
    # U: white, F: red, R: blue, B: orange, L: green, D: yellow
    if v > 200 and s < 40:
        return 'U'  # White
    elif 20 < h < 35:
        return 'D'  # Yellow
    elif 40 < h < 85:
        return 'L'  # Green (was F in MVP)
    elif 90 < h < 130:
        return 'R'  # Blue (was B in MVP)
    elif 10 < h < 20:
        return 'B'  # Orange (was L in MVP)
    elif 0 <= h <= 10 or 160 <= h <= 179:
        return 'F'  # Red (was R in MVP)
    return '?'


while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape

    # Define central square ROI
    size = 300
    start_x = w // 2 - size // 2
    start_y = h // 2 - size // 2

    roi = frame[start_y:start_y + size, start_x:start_x + size]

    # Draw 3x3 grid
    step = size // 3
    for i in range(1, 3):
        cv2.line(roi, (0, i * step), (size, i * step), (255, 255, 255), 2)
        cv2.line(roi, (i * step, 0), (i * step, size), (255, 255, 255), 2)

    # Draw bounding box
    cv2.rectangle(frame, (start_x, start_y),
                  (start_x + size, start_y + size),
                  (0, 255, 0), 2)

    if current_face < 6:
        cv2.putText(frame, f"Show Face: {face_names[current_face]}",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    cv2.putText(frame, "Press SPACE to capture, Q to quit",
                (30, 90), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2)

    cv2.imshow("Cube Solver MVP", frame)

    key = cv2.waitKey(1) & 0xFF

    # SPACE pressed → capture face
    if key == ord(' ') and current_face < 6:
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

        face = []

        for row in range(3):
            for col in range(3):
                cx = col * step + step // 2
                cy = row * step + step // 2

                sample = hsv[cy - 10:cy + 10, cx - 10:cx + 10]
                avg = np.mean(sample.reshape(-1, 3), axis=0)

                h_val, s_val, v_val = avg
                color = classify(h_val, s_val, v_val)

                face.append(color)

        face_str = "".join(face)
        print(f"{face_names[current_face]} face: {face_str}")

        if '?' in face_str:
            print("⚠️ Uncertain detection. Try again.")
            continue

        faces.append(face_str)
        current_face += 1

        if current_face == 6:
            print("\nAll faces captured. Processing...")

    elif key == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()


def create_cube_dict_from_faces(faces):
    """
    Creates a cube_dict from 6 face strings captured in U,R,F,D,L,B order.
    Assumes standard camera orientation for each face.
    """
    c = copy.deepcopy(solved_cube_dict)
    face_map = {
        "U": faces[0], "R": faces[1], "F": faces[2],
        "D": faces[3], "L": faces[4], "B": faces[5]
    }

    # Using standard cube orientation mapping
    # U face (viewed with F face pointing down)
    u_face = face_map['U']
    c['U']['BL'][0] = u_face[0]; c['U']['B'][0] = u_face[1]; c['U']['RB'][0] = u_face[2]
    c['U']['L'][0]  = u_face[3]; c['U']['U']    = u_face[4]; c['U']['R'][0]  = u_face[5]
    c['U']['LF'][0] = u_face[6]; c['U']['F'][0] = u_face[7]; c['U']['FR'][0] = u_face[8]

    # R face (viewed with F face pointing left)
    r_face = face_map['R']
    c['U']['RB'][2] = r_face[0]; c['U']['R'][1] = r_face[1]; c['U']['FR'][2] = r_face[2]
    c['R']['B'][1]  = r_face[3]; c['R']['R']    = r_face[4]; c['F']['R'][1]  = r_face[5]
    c['D']['RB'][1] = r_face[6]; c['D']['R'][1] = r_face[7]; c['D']['FR'][2] = r_face[8]

    # F face (viewed with U face pointing up)
    f_face = face_map['F']
    c['U']['LF'][2] = f_face[0]; c['U']['F'][1] = f_face[1]; c['U']['FR'][1] = f_face[2]
    c['L']['F'][1]  = f_face[3]; c['F']['F']    = f_face[4]; c['F']['R'][0]  = f_face[5]
    c['D']['LF'][2] = f_face[6]; c['D']['F'][1] = f_face[7]; c['D']['FR'][1] = f_face[8]

    # D face (viewed with F face pointing up)
    d_face = face_map['D']
    c['D']['LF'][0] = d_face[0]; c['D']['F'][0] = d_face[1]; c['D']['FR'][0] = d_face[2]
    c['D']['L'][0]  = d_face[3]; c['D']['D']    = d_face[4]; c['D']['R'][0]  = d_face[5]
    c['D']['BL'][0] = d_face[6]; c['D']['B'][0] = d_face[7]; c['D']['RB'][0] = d_face[8]

    # L face (viewed with F face pointing right)
    l_face = face_map['L']
    c['U']['BL'][2] = l_face[0]; c['U']['L'][1] = l_face[1]; c['U']['LF'][1] = l_face[2]
    c['B']['L'][1]  = l_face[3]; c['L']['L']    = l_face[4]; c['L']['F'][0]  = l_face[5]
    c['D']['BL'][2] = l_face[6]; c['D']['L'][1] = l_face[7]; c['D']['LF'][1] = l_face[8]

    # B face (viewed with U face pointing up, R on the left)
    b_face = face_map['B']
    c['U']['RB'][1] = b_face[0]; c['U']['B'][1] = b_face[1]; c['U']['BL'][1] = b_face[2]
    c['R']['B'][0]  = b_face[3]; c['B']['B']    = b_face[4]; c['B']['L'][0]  = b_face[5]
    c['D']['RB'][2] = b_face[6]; c['D']['B'][1] = b_face[7]; c['D']['BL'][1] = b_face[8]
    
    return c

# 🧩 Solve cube
if len(faces) == 6:
    print("\nAssembling cube from captured faces...")
    try:
        cube_dict = create_cube_dict_from_faces(faces)
        
        # Create and solve the cube
        my_cube = Cube(cube_dict=cube_dict, shuffle=False)
        
        print("Solving cube...")
        solver = SimpleSolver2(my_cube)
        solution = solver.solve()
        
        if not solver.cube.is_solved():
            print("Could not solve the cube. Please check face colors and order.")
        else:
            print(f"Solved in {len(solution)} moves:")
            # Make solution string more readable
            solution_str = ""
            for move, n in solution:
                if n == 1:
                    solution_str += move + " "
                elif n == 2:
                    solution_str += move + "2 "
                elif n == 3:
                    solution_str += move + "' "
            print(solution_str.strip())

    except Exception as e:
        print(f"An error occurred during solving: {e}")
        print("Please ensure the rubiks_core library is correctly installed and configured.")
