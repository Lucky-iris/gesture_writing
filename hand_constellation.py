import cv2
import mediapipe as mp
import numpy as np


def main() -> None:
    """
    Simple "hologram" / constellation-style hand visualizer.
    Uses the webcam to track a hand and renders only the hand
    skeleton on a dark, starry background.
    """
    mp_hands = mp.solutions.hands

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open default webcam (index 0).")

    # Try to limit resolution for better FPS (drivers may ignore this).
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    # Configure MediaPipe Hands
    with mp_hands.Hands(
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        # Keep a smoothed version of landmark points for less jitter.
        smoothed_pts = None
        # Canvas where we draw persistent strokes (air-writing) on a black background.
        draw_canvas = None
        # Previous and smoothed fingertip positions for cleaner lines.
        prev_point = None
        smooth_draw_point = None

        # Color palette for drawing (BGR) - darker, plus black.
        palette_colors = [
            (0, 0, 0),       # black
            (0, 170, 170),   # dark yellow
            (0, 170, 0),     # dark green
            (0, 0, 170),     # dark red
            (170, 0, 0),     # dark blue
            (170, 0, 170),   # dark magenta
            (200, 200, 200), # soft white
        ]
        current_color_idx = 1

        # Thickness options for drawing.
        thickness_options = [3, 6, 10]
        current_thickness_idx = 0

        # Fullscreen window.
        window_name = "Hand Constellation (press ESC to exit)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Mirror the image so it feels more natural.
            frame = cv2.flip(frame, 1)

            h, w, _ = frame.shape

            # Lazily initialize drawing canvas (strokes only, transparent over camera).
            if draw_canvas is None or draw_canvas.shape != frame.shape:
                draw_canvas = np.zeros_like(frame)

            # Downscale for faster hand detection, then map back to full size.
            scale = 0.6
            small_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

            # Prepare downscaled frame for MediaPipe (RGB)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_small)

            # Start from the live camera frame as background.
            canvas = frame.copy()

            # Draw a simple color palette at the top-left over the camera feed.
            palette_boxes = []
            box_size = 34
            margin = 10
            for i, color in enumerate(palette_colors):
                x1 = margin + i * (box_size + margin)
                y1 = margin
                x2 = x1 + box_size
                y2 = y1 + box_size
                palette_boxes.append((x1, y1, x2, y2))

                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)
                # Highlight currently selected color.
                if i == current_color_idx:
                    cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (230, 230, 230), 2)

            # Thickness selector (below palette).
            thickness_boxes = []
            ty1 = margin + box_size + margin
            t_box_w = 62
            t_box_h = 34
            for i, t in enumerate(thickness_options):
                x1 = margin + i * (t_box_w + margin)
                y1 = ty1
                x2 = x1 + t_box_w
                y2 = y1 + t_box_h
                thickness_boxes.append((x1, y1, x2, y2))

                cv2.rectangle(canvas, (x1, y1), (x2, y2), (20, 20, 20), -1)
                sample_color = palette_colors[current_color_idx]
                cv2.line(
                    canvas,
                    (x1 + 10, y1 + t_box_h // 2),
                    (x2 - 10, y1 + t_box_h // 2),
                    sample_color,
                    t,
                    cv2.LINE_AA,
                )
                if i == current_thickness_idx:
                    cv2.rectangle(canvas, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (230, 230, 230), 2)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Convert normalized points back to full-resolution pixel coordinates.
                    pts = []
                    for lm in hand_landmarks.landmark:
                        x = int(lm.x * w)
                        y = int(lm.y * h)
                        pts.append((x, y))

                    # Temporal smoothing with exponential moving average.
                    alpha = 0.6  # 0–1, lower = smoother but more lag
                    if smoothed_pts is None or len(smoothed_pts) != len(pts):
                        smoothed_pts = np.array(pts, dtype=np.float32)
                    else:
                        smoothed_pts = alpha * np.array(pts, dtype=np.float32) + (1 - alpha) * smoothed_pts

                    int_pts = [(int(p[0]), int(p[1])) for p in smoothed_pts]

                    # Key landmarks
                    index_tip = int_pts[8]
                    middle_tip = int_pts[12]
                    thumb_tip = int_pts[4]
                    pinky_tip = int_pts[20]

                    # Extra smoothing only for the drawing point to remove bumps.
                    tip_vec = np.array(index_tip, dtype=np.float32)
                    if smooth_draw_point is None:
                        smooth_draw_point = tip_vec
                    else:
                        # Smoothing for the drawing point to keep motion clean,
                        # but with less lag so it follows your finger better.
                        smooth_draw_point = 0.4 * tip_vec + 0.6 * smooth_draw_point
                    smooth_index = (int(smooth_draw_point[0]), int(smooth_draw_point[1]))

                    # Distances for gesture detection.
                    pinch_index = np.hypot(
                        index_tip[0] - thumb_tip[0],
                        index_tip[1] - thumb_tip[1],
                    )
                    pinch_middle = np.hypot(
                        middle_tip[0] - thumb_tip[0],
                        middle_tip[1] - thumb_tip[1],
                    )

                    pinch_threshold = 40  # pixels

                    # Gestures:
                    # - thumb + index pinch -> draw
                    # - thumb + middle pinch -> erase
                    is_erase = pinch_middle < pinch_threshold
                    is_draw = (not is_erase) and (pinch_index < pinch_threshold)

                    # Check if fingertip is inside any palette box while pinched -> change color.
                    in_palette = False
                    for i, (x1, y1, x2, y2) in enumerate(palette_boxes):
                        if x1 <= index_tip[0] <= x2 and y1 <= index_tip[1] <= y2:
                            in_palette = True
                            if is_draw:
                                current_color_idx = i
                            break

                    # Check thickness selection (use the draw pinch).
                    in_thickness = False
                    for i, (x1, y1, x2, y2) in enumerate(thickness_boxes):
                        if x1 <= index_tip[0] <= x2 and y1 <= index_tip[1] <= y2:
                            in_thickness = True
                            if is_draw:
                                current_thickness_idx = i
                            break

                    # Draw colored pointers for each fingertip.
                    current_color = palette_colors[current_color_idx]
                    finger_tip_indices = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
                    finger_colors = [
                        (0, 0, 170),        # thumb - dark red
                        current_color,      # index - current drawing color
                        (170, 0, 0),        # middle - dark blue
                        (0, 170, 170),      # ring - dark yellow
                        (170, 0, 170),      # pinky - dark magenta
                    ]
                    for idx, color in zip(finger_tip_indices, finger_colors):
                        fx, fy = int_pts[idx]
                        cv2.circle(canvas, (fx, fy), 8, color, -1, cv2.LINE_AA)

                    # If we are interacting with UI, do not draw/erase.
                    if in_palette or in_thickness:
                        is_draw = False
                        is_erase = False

                    if is_draw:
                        # Allow small movements but still filter out micro-jitter.
                        step_min = 1.5
                        # Ignore very large jumps (tracking glitches) so lines don't spike.
                        step_max = 60.0
                        if prev_point is not None:
                            step = np.hypot(
                                smooth_index[0] - prev_point[0],
                                smooth_index[1] - prev_point[1],
                            )
                            if step_min < step < step_max:
                                # Core bright line in the current color.
                                cv2.line(
                                    draw_canvas,
                                    prev_point,
                                    smooth_index,
                                    current_color,
                                    thickness_options[current_thickness_idx],
                                    cv2.LINE_AA,
                                )
                        prev_point = smooth_index
                    elif is_erase:
                        # Erase using the middle-finger pinch gesture.
                        cv2.circle(draw_canvas, smooth_index, 60, (0, 0, 0), -1, cv2.LINE_AA)
                        prev_point = None
                    else:
                        prev_point = None

                    # Optional: draw a hologram-style hand skeleton as a guide.
                    draw_hand_constellation(canvas, int_pts, mp_hands.HAND_CONNECTIONS)

                    # Visualize the drawing fingertip and gesture state.
                    cv2.circle(canvas, smooth_index, 8, current_color, -1, cv2.LINE_AA)
                    status_text = ""
                    status_color = (0, 220, 0)
                    if in_palette or in_thickness:
                        status_text = "SELECT"
                    elif is_draw:
                        status_text = "DRAW"
                    elif is_erase:
                        status_text = "ERASE"
                        status_color = (0, 200, 255)
                    if status_text:
                        cv2.putText(
                            canvas,
                            status_text,
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.0,
                            status_color,
                            2,
                            cv2.LINE_AA,
                        )

                    # Only use the first detected hand.
                    break

            # Create a glowing version of the strokes and blend with UI / hand guide.
            if draw_canvas is not None:
                # Darker, subtler glow.
                glow = cv2.GaussianBlur(draw_canvas, (0, 0), 5)
                strokes_with_glow = cv2.addWeighted(glow, 0.7, draw_canvas, 1.0, 0)
                final_frame = cv2.addWeighted(canvas, 1.0, strokes_with_glow, 1.0, 0)
            else:
                final_frame = canvas

            cv2.imshow(window_name, final_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("c") and draw_canvas is not None:
                # Clear the drawing.
                draw_canvas[:] = 0
            elif key == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()


def create_starfield(height: int, width: int) -> np.ndarray:
    """
    Create a subtle starfield background for the hologram effect.
    """
    # Start with a very dark background.
    background = np.zeros((height, width, 3), dtype=np.uint8)

    # Randomly place some stars.
    num_stars = (height * width) // 3000  # density factor
    ys = np.random.randint(0, height, size=num_stars)
    xs = np.random.randint(0, width, size=num_stars)

    # Light, slightly bluish/greenish stars.
    for x, y in zip(xs, ys):
        color = (
            int(np.random.randint(160, 255)),  # B
            int(np.random.randint(200, 255)),  # G
            int(np.random.randint(160, 255)),  # R
        )
        radius = int(np.random.choice([1, 1, 1, 2]))
        cv2.circle(background, (x, y), radius, color, -1)

    return background


def draw_hand_constellation(
    canvas: np.ndarray,
    pts,
    connections,
) -> None:
    """
    Draws a stylized constellation-like hand skeleton onto the canvas.
    """
    # Glow effect: draw slightly thicker, blurred-looking lines first.
    # Outer glow (softer, thicker lines)
    # Darker hologram skeleton so it's not too bright.
    glow_color_outer = (40, 170, 170)  # dark yellow-cyan
    glow_color_inner = (0, 170, 120)   # dark teal

    for connection in connections:
        start_idx, end_idx = connection
        x1, y1 = pts[start_idx]
        x2, y2 = pts[end_idx]
        cv2.line(canvas, (x1, y1), (x2, y2), glow_color_outer, 6, cv2.LINE_AA)

    for connection in connections:
        start_idx, end_idx = connection
        x1, y1 = pts[start_idx]
        x2, y2 = pts[end_idx]
        cv2.line(canvas, (x1, y1), (x2, y2), glow_color_inner, 2, cv2.LINE_AA)

    # Draw joints as bright points.
    for (x, y) in pts:
        cv2.circle(canvas, (x, y), 4, (220, 220, 220), -1, cv2.LINE_AA)
        cv2.circle(canvas, (x, y), 8, (0, 170, 170), 1, cv2.LINE_AA)


if __name__ == "__main__":
    main()

