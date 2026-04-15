from rubiks_core.cubes.cube import Cube
from rubiks_core.cubes.cube_3d import Cube3D
from rubiks_core.cubes.cube_capture import CubeCapture
from rubiks_core.solvers.simple_solver_2 import SimpleSolver2
from vpython import vector
from tqdm import tqdm

# Detect cube with camera
cube_cap = CubeCapture(video_capture=0, debug=False)
cube_dict = cube_cap.capture_cube()

# Create Cube object
cube = Cube(cube_dict)

# Check if the cube is already solved
if cube.is_solved():
    print("The cube is already solved!")
    exit()

# Generate solution for the cube
print("Generating solution for the cube")
solver = SimpleSolver2(cube)
try:
    solution = solver.solve()
except RuntimeError as e:
    print(f"\n[ERROR] Solver failed: {e}")
    print("        This usually means the cube scan produced an invalid state.")
    print("        Please re-run the program and re-scan all 6 faces carefully.")
    exit(1)
print("Solution found")

# Show solution
print("Display solution")
mean_colors = cube_cap.mean_colors/255
mean_colors = [mean_colors[0], *mean_colors[1:-1][::-1], mean_colors[-1]]
cube_3d = Cube3D(
    cube_dict,
    move_time = 1,
    wait_time = 0.1,
    colors_dict = {f: vector(*c) for f, c in zip(cube_dict.keys(), mean_colors)}
)

# Make the moves on the physical cube
print("Making moves")
for move in tqdm(solution):
    cube_3d.move(move)
