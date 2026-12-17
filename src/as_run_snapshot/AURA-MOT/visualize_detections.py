import cv2
import numpy as np
from transform.kitti import TransformationKitti
from inputs.bbox import Bbox2d

sequence = "0016"
image_dims = {'0016': (1224, 370), '0017': (1224, 370), '0018': (1238, 376), '0019': (1238, 376), '0020': (1241, 376)}
image_width, image_height = image_dims[sequence]
image = cv2.imread(f"/home/umusa/JMODT/yolo_inference_results/0016/000208.jpg")  # Adjust path
if image is None:
    raise FileNotFoundError(f"Image not found: path_to_kitti_data/image_02/{sequence}/000208.png")
transform = TransformationKitti(prefix="/home/umusa/JMODT/EagerMOT/inputs/training", sequence=sequence)

# YOLO detections
yolo_dets = [
    [0, 600.88, 173.08, 637.87, 204.03, 0.90],
    [1, 26.60, 146.63, 57.73, 239.87, 0.90],
    [1, 47.00, 149.30, 79.80, 240.61, 0.90],
    [0, 1045.51, 185.07, 1157.19, 233.29, 0.90],
    [1, 31.50, 146.33, 66.85, 240.15, 0.90],
    [0, 960.29, 184.30, 1063.79, 225.56, 0.90]
]

# Draw 2D boxes
for det in yolo_dets:
    class_id, x_min, y_min, x_max, y_max, conf = det
    color = (0, 255, 0) if class_id == 1 else (0, 0, 255)
    cv2.rectangle(image, (int(x_min), int(y_min)), (int(x_max), int(y_max)), color, 2)
    cv2.putText(image, f"2D ID:{int(class_id)} Conf:{conf:.2f}", (int(x_min), int(y_min)-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

# CenterPoint detections
centerpoint_dets = [
    [0, 13.8327, 1.5005, 24.1631, -1.5712, 3.4988, 1.4688, 1.6294, 0.8890],
    [0, 16.3271, 1.7345, 24.1810, -1.5992, 4.0071, 1.3774, 1.6752, 0.8062],
    [0, 0.6843, 1.2082, 36.9696, -1.6371, 3.3750, 1.3847, 1.5582, 0.8006],
    [1, 6.4374, 1.3866, 7.7800, -3.0177, 0.8550, 1.7554, 0.5515, 0.7121],
    [0, -8.0173, 0.9267, 45.5412, -1.4193, 3.5526, 1.6445, 1.6439, 0.5752],
    [0, 19.3849, 1.7187, 24.4876, -4.4731, 3.9999, 1.5072, 1.5803, 0.4830],
    [1, -11.1032, 1.1105, 14.4883, -1.0465, 0.9412, 1.7586, 0.5861, 0.3484]
]

# Project 3D boxes to 2D
for det in centerpoint_dets:
    class_id, x, y, z, yaw, l, w, h, conf = det
    if conf < 0.5:
        print(f"[INFO] Skipping low-confidence detection: ID={class_id}, Conf={conf:.2f}")
        continue
    point_3d = np.array([[x, y, z]])
    point_2d = transform.img_from_lidar(point_3d, cam="image_02")
    u, v = point_2d[0]
    if not (0 <= u <= image_width and 0 <= v <= image_height):
        print(f"[WARNING] Projection out of bounds: ID={class_id}, u={u:.2f}, v={v:.2f}")
        continue
    # Approximate 2D box size (scale by object dimensions and distance)
    size = min(50 * (10 / z), 100)  # Scale inversely with z-distance
    top_left = (int(u - size), int(v - size))
    bottom_right = (int(u + size), int(v + size))
    color = (0, 255, 0) if class_id == 1 else (0, 0, 255)
    for i in range(top_left[0], bottom_right[0], 10):
        cv2.line(image, (i, top_left[1]), (min(i+5, bottom_right[0]), top_left[1]), color, 1)
        cv2.line(image, (i, bottom_right[1]), (min(i+5, bottom_right[0]), bottom_right[1]), color, 1)
    for i in range(top_left[1], bottom_right[1], 10):
        cv2.line(image, (top_left[0], i), (top_left[0], min(i+5, bottom_right[1])), color, 1)
        cv2.line(image, (bottom_right[0], i), (bottom_right[0], min(i+5, bottom_right[1])), color, 1)
    cv2.putText(image, f"3D ID:{int(class_id)} Conf:{conf:.2f}", (int(u), int(v)-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

cv2.imwrite(f"visualized_detections_{sequence}_000208.jpg", image)
print(f"[INFO] Visualization saved to visualized_detections_{sequence}_000208.jpg")