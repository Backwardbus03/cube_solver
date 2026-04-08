from time import sleep
from .configs import *
from ..solvers.simple_solver import *
import matplotlib.pyplot as plt
from itertools import product
import numpy as np
import copy
import cv2


def classify_colors(point_colors):
    """
    Classifies sticker colors based on the center pieces using the LAB color space.
    This method assumes the 6 center pieces of the captured faces represent
    the 6 unique colors of the cube. It uses these as fixed references
    to classify all 54 stickers. This is more robust than k-means as it's
    not an iterative algorithm and relies on the ground-truth of center pieces.
    """
    # Convert all colors to LAB space for more accurate color distance calculation.
    # cvtColor expects a 3-dimensional array of uint8.
    point_colors_rgb_uint8 = np.uint8(point_colors).reshape((-1, 1, 3))
    point_colors_lab = cv2.cvtColor(point_colors_rgb_uint8, cv2.COLOR_RGB2LAB)
    point_colors_lab = np.float32(point_colors_lab.reshape((-1, 3)))

    # Extract the 6 center sticker colors, which are used as the reference points.
    # These are at indices 4, 13, 22, 31, 40, 49 in the 54-sticker list.
    center_indices = np.arange(4, 54, 9)
    calibrated_centers_lab = point_colors_lab[center_indices]

    # For each of the 54 stickers, find the closest center color in LAB space.
    # The index of the closest center (0-5) becomes the sticker's class.
    face_values = np.array([
        np.argmin(np.linalg.norm(calibrated_centers_lab - sticker_lab, axis=-1))
        for sticker_lab in point_colors_lab
    ])

    # Sanity check: After classification, we should have exactly 9 stickers per class.
    # If not, it means the colors are too ambiguous for this method.
    unique, counts = np.unique(face_values, return_counts=True)
    if len(counts) != 6 or not all(c == 9 for c in counts):
        print(f"Color classification failed. Sticker counts per color: {counts}. Expected 9 for each.")
        print("This may be due to extreme lighting, non-standard cube colors, or incorrect center detection.")
        return None, None
    
    print("\tFinished color classification.")

    # The mean colors for visualization are the original RGB colors of the center pieces.
    mean_colors_rgb = point_colors[center_indices]

    return face_values, mean_colors_rgb


class CubeCapture:
    """
        Class for generating a cube object by rotating a physical cube
        and taking photos with a webcam
    """

    def __init__(self, video_capture=0, debug=False):
        self.n_video_capture = video_capture
        self.pos = np.load(r"C:\Users\sumed\Desktop\MVProject\rubiks_core\saved_positions\position_01.npy")
        self.i = 0
        self.debug = debug

    def take_face_pictures(self):
        """
            Make a list of all colors detected
            rotate the cube to show the appropiate
            face to the camera
        """        
        color_list = []

        # Detect UP face
        color_list.append(self.__detect_face__())

        # Detect LEFT face
        # self.cube_robot.flip()
        color_list.append(self.__detect_face__())

        # Detect FRONT face
        # self.cube_robot.move_plate(1)
        # self.cube_robot.flip()
        color_list.append(self.__detect_face__())

        # Detect RIGHT face
        # self.cube_robot.flip()
        color_list.append(self.__detect_face__())

        # Detect BACK face
        # self.cube_robot.flip()
        color_list.append(self.__detect_face__())

        # Detect DOWN face
        # self.cube_robot.move_plate(-1)
        # self.cube_robot.flip()
        color_list.append(self.__detect_face__())

        # Restore
        # self.cube_robot.flip()
        # self.cube_robot.flip()
        # self.cube_robot.move_plate(1)


        # Reformat to RGB
        color_list = np.vstack(color_list)
        color_list[:, [0, 2]] = color_list[:, [2, 0]]  # BGR to RGB
        return color_list

    def record_faces(self):
        """
            Make a list of all colors detected
            rotate the cube to show the appropiate
            face to the camera
        """
        # cap = cv2.VideoCapture(self.n_video_capture)
        cap = cv2.VideoCapture(self.n_video_capture)

        face_names = ["Up-White", "Left-Green", "Front-Red", "Right-Blue", "Back-Orange", "Down-Yellow"]
        current_face = 0
        color_list = []

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame from webcam. Please check your webcam connection.")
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
                          
            # Draw circles for sampled points
            for pos in self.pos:
                cv2.circle(frame, tuple(pos), 8, (255, 0, 0), 2)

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
                color_list.append(self.__detect_face__(frame=frame.copy()))
                current_face += 1

                if current_face == 6:
                    print("\nAll faces captured. Processing...")
                    break

            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        
        if len(color_list) < 6:
            print("Capture cancelled or incomplete.")
            exit()

        color_list = np.vstack(color_list)
        color_list[:, [0, 2]] = color_list[:, [2, 0]]  # BGR to RGB
        return color_list

    def __detect_face__(self, r=detection_radius_def, frame=None):
        """
            Take a picture of a face of the cube and extract the colors
            of the stickers in the face
        """
        if frame is None:
            sleep(0.5)
            self.vc = cv2.VideoCapture(self.n_video_capture)
            ret, frame = self.vc.read()
            if not ret:
                print("Failed to take frame")
                exit()
            self.vc.release()
            
        print(f"\tTaking face images ({self.i + 1}/6)")
        self.i += 1

        # We need to make sure positions are converted from (x,y) to (y,x) for indexing into numpy arrays
        # The stored pos values might just be (x, y) coordinates
        
        # Group indices back to points and calculate mean directly from image
        color_means = []
        for x, y in self.pos:
            y_min = max(0, y - r)
            y_max = min(frame.shape[0], y + r + 1)
            x_min = max(0, x - r)
            x_max = min(frame.shape[1], x + r + 1)
            
            roi = frame[y_min:y_max, x_min:x_max]
            mean_color = np.mean(roi, axis=(0,1))
            color_means.append(mean_color)
            
        return np.array(color_means)

    def get_cube_dict(self, values):
        """
            Assign the pieces in the order
            the pictures are taken
        """
        c = copy.deepcopy(solved_cube_dict)
        dir_name = ['U', 'L', 'F', 'R', 'B', 'D']

        c["U"]["RB"][0] = dir_name[values[0]]
        c["U"]["R"][0]  = dir_name[values[1]]
        c["U"]["FR"][0] = dir_name[values[2]]
        c["U"]["B"][0]  = dir_name[values[3]]
        c["U"]["U"]     = dir_name[values[4]]
        c["U"]["F"][0]  = dir_name[values[5]]
        c["U"]["BL"][0] = dir_name[values[6]]
        c["U"]["L"][0]  = dir_name[values[7]]
        c["U"]["LF"][0] = dir_name[values[8]]

        c["U"]["BL"][2] = dir_name[values[9]]
        c["U"]["L"][1]  = dir_name[values[10]]
        c["U"]["LF"][1] = dir_name[values[11]]
        c["B"]["L"][1]  = dir_name[values[12]]
        c["L"]["L"]     = dir_name[values[13]]
        c["L"]["F"][0]  = dir_name[values[14]]
        c["D"]["BL"][2] = dir_name[values[15]]
        c["D"]["L"][1]  = dir_name[values[16]]
        c["D"]["LF"][1] = dir_name[values[17]]

        c["D"]["LF"][2] = dir_name[values[18]]
        c["L"]["F"][1]  = dir_name[values[19]]
        c["U"]["LF"][2] = dir_name[values[20]]
        c["D"]["F"][1]  = dir_name[values[21]]
        c["F"]["F"]     = dir_name[values[22]]
        c["U"]["F"][1]  = dir_name[values[23]]
        c["D"]["FR"][1] = dir_name[values[24]]
        c["F"]["R"][0]  = dir_name[values[25]]
        c["U"]["FR"][1] = dir_name[values[26]]

        c["D"]["FR"][2] = dir_name[values[27]]
        c["F"]["R"][1]  = dir_name[values[28]]
        c["U"]["FR"][2] = dir_name[values[29]]
        c["D"]["R"][1]  = dir_name[values[30]]
        c["R"]["R"]     = dir_name[values[31]]
        c["U"]["R"][1]  = dir_name[values[32]]
        c["D"]["RB"][1] = dir_name[values[33]]
        c["R"]["B"][0]  = dir_name[values[34]]
        c["U"]["RB"][1] = dir_name[values[35]]

        c["D"]["RB"][2] = dir_name[values[36]]
        c["R"]["B"][1]  = dir_name[values[37]]
        c["U"]["RB"][2] = dir_name[values[38]]
        c["D"]["B"][1]  = dir_name[values[39]]
        c["B"]["B"]     = dir_name[values[40]]
        c["U"]["B"][1]  = dir_name[values[41]]
        c["D"]["BL"][1] = dir_name[values[42]]
        c["B"]["L"][0]  = dir_name[values[43]]
        c["U"]["BL"][1] = dir_name[values[44]]

        c["D"]["RB"][0] = dir_name[values[45]]
        c["D"]["B"][0]  = dir_name[values[46]]
        c["D"]["BL"][0] = dir_name[values[47]]
        c["D"]["R"][0]  = dir_name[values[48]]
        c["D"]["D"]     = dir_name[values[49]]
        c["D"]["L"][0]  = dir_name[values[50]]
        c["D"]["FR"][0] = dir_name[values[51]]
        c["D"]["F"][0]  = dir_name[values[52]]
        c["D"]["LF"][0] = dir_name[values[53]]

        return c

    def __plot_3d_scatter_plot__(self, point_colors):
        """
            Show 3D scatter plot of the color points
            each point gets colored with it's color
        """
        point_colors_t = point_colors.T

        # Make plot
        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        ax.scatter(*point_colors_t, s=100, c=point_colors / 255)
        ax.set_xlabel("R")
        ax.set_ylabel("G")
        ax.set_zlabel("B")
        plt.show()

    def capture_cube(self):
        """
            Create dictionary representing the
            cube that was captured by the camera
        """
        # self.cube_robot.un_hold()

        print("Taking pictures and getting colors")
        color_list = self.record_faces()

        if self.debug:
            self.__plot_3d_scatter_plot__(color_list)

        print("Classify colors")
        face_values, mean_colors = classify_colors(color_list)
        if face_values is None:
            print("Couldn't classify colors correctly, you need to have consistent lighting conditions")
            exit()
        self.mean_colors = mean_colors

        return self.get_cube_dict(face_values)