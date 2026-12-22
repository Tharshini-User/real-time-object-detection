
import cv2
import os
import math
from ultralytics import YOLO


# ==========================================
# VIDEO DETECTION AND TRAFFIC ANALYTICS
# ==========================================

def detect_objects_in_video(video_path):

    # ==========================================
    # VALIDATE VIDEO PATH
    # ==========================================

    if not os.path.isfile(video_path):
        raise FileNotFoundError(
            f"Video Not Found: {video_path}"
        )

    # ==========================================
    # INITIALIZE MODEL FOR EACH VIDEO
    # ==========================================

    model = YOLO("yolo26n.pt")

    # ==========================================
    # OPEN VIDEO
    # ==========================================

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video.")

    print("Video opened successfully!")

    # ==========================================
    # VIDEO VALIDATION AND PROPERTIES
    # ==========================================

    fps = float(cap.get(cv2.CAP_PROP_FPS))

    total_frames_value = float(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    # Validate FPS
    if not math.isfinite(fps) or fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    # Validate frame count
    if (
        not math.isfinite(total_frames_value)
        or total_frames_value <= 0
    ):
        cap.release()
        raise ValueError("Video contains no frames.")

    total_frames = int(total_frames_value)

    # Validate video dimensions
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions.")

    # Calculate video duration
    video_duration_seconds = total_frames / fps

    frame_size = (width, height)

    print("FPS:", fps)
    print("Frame Size:", frame_size)

    print(
        "Video Duration:",
        round(video_duration_seconds, 2),
        "seconds"
    )

    # ==========================================
    # CREATE OUTPUT DIRECTORY
    # ==========================================

    os.makedirs("outputs", exist_ok=True)

    filename = os.path.splitext(
        os.path.basename(video_path)
    )[0]

    output_path = os.path.join(
        "outputs",
        f"{filename}_vehicle_counted.mp4"
    )

    # ==========================================
    # INITIALIZE VIDEO WRITER
    # ==========================================

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    out = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (1280, 720)
    )

    if not out.isOpened():
        cap.release()
        out.release()

        raise ValueError(
            "Unable to initialize output video writer."
        )

    # ==========================================
    # OBJECT DETECTION DATA
    # ==========================================

    object_count = {}

    unique_objects = {}

    # ==========================================
    # VEHICLE CLASSES
    # ==========================================

    vehicle_classes = [
        "car",
        "truck",
        "bus",
        "motorcycle"
    ]

    # ==========================================
    # VEHICLE COUNTING DATA
    # ==========================================

    counted_ids = set()

    vehicle_count_up = 0

    vehicle_count_down = 0

    vehicle_count = 0

    # ==========================================
    # CLASS-WISE DIRECTIONAL COUNTS
    # ==========================================

    upward_counts = {
        class_name: 0
        for class_name in vehicle_classes
    }

    downward_counts = {
        class_name: 0
        for class_name in vehicle_classes
    }

    # ==========================================
    # VIRTUAL COUNTING LINE
    # ==========================================

    line_y = 480

    previous_positions = {}

    # ==========================================
    # ANALYTICS CALCULATION FUNCTION
    # ==========================================

    def calculate_traffic_analytics():

        current_total = (
            vehicle_count_up + vehicle_count_down
        )

        # Calculate direction percentages
        if current_total > 0:

            upward_percentage = round(
                (vehicle_count_up / current_total) * 100,
                2
            )

            downward_percentage = round(
                (vehicle_count_down / current_total) * 100,
                2
            )

        else:

            upward_percentage = 0

            downward_percentage = 0

        # Calculate total class-wise counts
        total_class_counts = {

            class_name: (
                upward_counts[class_name]
                + downward_counts[class_name]
            )

            for class_name in vehicle_classes
        }

        # Calculate vehicle-type percentages
        class_percentages = {}

        for class_name, count in total_class_counts.items():

            if current_total > 0:

                class_percentages[class_name] = round(
                    (count / current_total) * 100,
                    2
                )

            else:

                class_percentages[class_name] = 0

        # Determine dominant traffic direction
        if vehicle_count_up > vehicle_count_down:

            dominant_direction = "Upward"

        elif vehicle_count_down > vehicle_count_up:

            dominant_direction = "Downward"

        else:

            dominant_direction = "Equal"

        # Calculate traffic difference
        traffic_difference = abs(
            vehicle_count_up - vehicle_count_down
        )

        # Calculate most common vehicle
        if current_total > 0:

            most_common_vehicle = max(
                total_class_counts,
                key=total_class_counts.get
            )

            most_common_count = total_class_counts[
                most_common_vehicle
            ]

            most_common_percentage = round(
                (most_common_count / current_total) * 100,
                2
            )

        else:

            most_common_vehicle = "None"

            most_common_count = 0

            most_common_percentage = 0

        # Return calculated analytics
        return {

            "vehicle_count": current_total,

            "upward_percentage": upward_percentage,

            "downward_percentage": downward_percentage,

            "total_class_counts": total_class_counts,

            "class_percentages": class_percentages,

            "dominant_direction": dominant_direction,

            "traffic_difference": traffic_difference,

            "most_common_vehicle": most_common_vehicle,

            "most_common_count": most_common_count,

            "most_common_percentage": most_common_percentage
        }

    # ==========================================
    # VIDEO PROCESSING
    # ==========================================

    processed_frames = 0

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Resize frame
            frame = cv2.resize(
                frame,
                (1280, 720)
            )

            # ==========================================
            # OBJECT TRACKING
            # ==========================================

            results = model.track(
                frame,
                persist=True,
                conf=0.5,
                verbose=False
            )

            result = results[0]

            # ==========================================
            # PROCESS DETECTED OBJECTS
            # ==========================================

            for box in result.boxes:

                # Check tracking ID availability
                if box.id is None:
                    continue

                track_id = int(box.id[0])

                class_id = int(box.cls[0])

                class_name = result.names[class_id]

                # Filter vehicle classes
                if class_name not in vehicle_classes:
                    continue

                # Extract bounding box coordinates
                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )

                # Calculate object centre
                center_y = (y1 + y2) // 2

                # ==========================================
                # CHECK PREVIOUS VEHICLE POSITION
                # ==========================================

                previous_y = previous_positions.get(
                    track_id
                )

                # ==========================================
                # VIRTUAL LINE CROSSING
                # ==========================================

                if previous_y is not None:

                    crossed_up = (
                        previous_y > line_y >= center_y
                    )

                    crossed_down = (
                        previous_y < line_y <= center_y
                    )

                    # Count each tracking ID only once
                    if track_id not in counted_ids:

                        if crossed_up:

                            counted_ids.add(track_id)

                            vehicle_count_up += 1

                            upward_counts[class_name] += 1

                            print(
                                f"Vehicle ID: {track_id} "
                                f"crossed upwards!"
                            )

                        elif crossed_down:

                            counted_ids.add(track_id)

                            vehicle_count_down += 1

                            downward_counts[class_name] += 1

                            print(
                                f"Vehicle ID: {track_id} "
                                f"crossed downwards!"
                            )

                # Update previous position
                previous_positions[track_id] = center_y

                # ==========================================
                # STORE UNIQUE TRACKING IDS
                # ==========================================

                if class_name not in unique_objects:

                    unique_objects[class_name] = set()

                unique_objects[class_name].add(track_id)

                # ==========================================
                # COUNT DETECTION OCCURRENCES
                # ==========================================

                object_count[class_name] = (
                    object_count.get(class_name, 0) + 1
                )

            # ==========================================
            # UPDATE LIVE TRAFFIC ANALYTICS
            # ==========================================

            analytics = calculate_traffic_analytics()

            vehicle_count = analytics["vehicle_count"]

            upward_percentage = analytics["upward_percentage"]

            downward_percentage = analytics["downward_percentage"]

            total_class_counts = analytics["total_class_counts"]

            class_percentages = analytics["class_percentages"]

            dominant_direction = analytics["dominant_direction"]

            traffic_difference = analytics["traffic_difference"]

            most_common_vehicle = analytics["most_common_vehicle"]

            most_common_count = analytics["most_common_count"]

            most_common_percentage = analytics["most_common_percentage"]

            # ==========================================
            # DRAW VIDEO ANNOTATIONS
            # ==========================================

            annotated_frame = result.plot()

            # Draw virtual counting line
            cv2.line(
                annotated_frame,
                (0, line_y),
                (1280, line_y),
                (0, 0, 255),
                2
            )

            # ==========================================
            # UPWARD TRAFFIC PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (20, 20),
                (350, 240),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                f"Upward: {vehicle_count_up}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Cars: {upward_counts['car']}",
                (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Trucks: {upward_counts['truck']}",
                (30, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Buses: {upward_counts['bus']}",
                (30, 170),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Motorcycles: {upward_counts['motorcycle']}",
                (30, 210),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # ==========================================
            # DOWNWARD TRAFFIC PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (20, 250),
                (350, 470),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                f"Downward: {vehicle_count_down}",
                (30, 280),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Cars: {downward_counts['car']}",
                (30, 320),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Trucks: {downward_counts['truck']}",
                (30, 360),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Buses: {downward_counts['bus']}",
                (30, 400),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Motorcycles: {downward_counts['motorcycle']}",
                (30, 440),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            # ==========================================
            # TOTAL TRAFFIC PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (20, 550),
                (400, 620),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                f"Total: {vehicle_count}",
                (30, 595),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            # ==========================================
            # TRAFFIC PERCENTAGE PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (900, 20),
                (1250, 150),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                f"Upward: {upward_percentage}%",
                (920, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Downward: {downward_percentage}%",
                (920, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

            # ==========================================
            # VEHICLE DISTRIBUTION PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (900, 180),
                (1250, 400),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                "VEHICLE DISTRIBUTION",
                (920, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            y_position = 260

            for class_name, percentage in class_percentages.items():

                cv2.putText(
                    annotated_frame,
                    f"{class_name.capitalize()}: {percentage}%",
                    (920, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                y_position += 40

            # ==========================================
            # TRAFFIC SUMMARY PANEL
            # ==========================================

            cv2.rectangle(
                annotated_frame,
                (900, 430),
                (1250, 610),
                (0, 0, 0),
                -1
            )

            cv2.putText(
                annotated_frame,
                f"Dominant: {dominant_direction}",
                (920, 475),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Difference: {traffic_difference}",
                (920, 520),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Most Common: {most_common_vehicle}",
                (920, 565),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Count: {most_common_count}",
                (920, 600),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2
            )

            # ==========================================
            # SAVE ANNOTATED VIDEO FRAME
            # ==========================================

            out.write(annotated_frame)

            processed_frames += 1

    finally:

        # Always release video resources
        cap.release()

        out.release()

        cv2.destroyAllWindows()

    # ==========================================
    # VALIDATE PROCESSED FRAMES
    # ==========================================

    if processed_frames == 0:

        raise ValueError(
            "No readable frames found in the video. "
            "Please upload a valid video."
        )

    # ==========================================
    # FINAL ANALYTICS
    # ==========================================

    analytics = calculate_traffic_analytics()

    vehicle_count = analytics["vehicle_count"]

    upward_percentage = analytics["upward_percentage"]

    downward_percentage = analytics["downward_percentage"]

    total_class_counts = analytics["total_class_counts"]

    class_percentages = analytics["class_percentages"]

    dominant_direction = analytics["dominant_direction"]

    traffic_difference = analytics["traffic_difference"]

    most_common_vehicle = analytics["most_common_vehicle"]

    most_common_count = analytics["most_common_count"]

    most_common_percentage = analytics["most_common_percentage"]

    # ==========================================
    # UNIQUE OBJECT COUNTS
    # ==========================================

    unique_counts = {

        class_name: len(
            unique_objects.get(class_name, set())
        )

        for class_name in vehicle_classes
    }

    # ==========================================
    # PRINT FINAL RESULTS
    # ==========================================

    print("\nVehicle Counting Completed!")

    print("\nProcessed Frames:", processed_frames)

    print("\nUpward Vehicles:", vehicle_count_up)

    print("Downward Vehicles:", vehicle_count_down)

    print("Total Vehicles Crossed:", vehicle_count)

    print("\nUpward Class-wise Counts:")

    print(upward_counts)

    print("\nDownward Class-wise Counts:")

    print(downward_counts)

    print("\nTotal Class-wise Counts:")

    print(total_class_counts)

    print("\nUpward Traffic Percentage:")

    print(f"{upward_percentage}%")

    print("\nDownward Traffic Percentage:")

    print(f"{downward_percentage}%")

    print("\nVehicle Type Percentages:")

    print(class_percentages)

    print("\nTraffic Direction Analysis:")

    print("Dominant Direction:", dominant_direction)

    print("\nTraffic Difference:")

    print(traffic_difference)

    print("\nMost Frequently Counted Vehicle:")

    print(most_common_vehicle)

    print("Count:", most_common_count)

    print("\nMost Common Vehicle Traffic Share:")

    print(f"{most_common_percentage}%")

    print("\nObject Detection Counts:")

    print(object_count)

    print("\nUnique Object Counts:")

    print(unique_counts)

    print("\nVideo Duration:")

    print(f"{video_duration_seconds:.2f} seconds")

    print("\nOutput Video:")

    print(output_path)

    # ==========================================
    # RETURN RESULTS
    # ==========================================

    return {

        "object_counts": object_count,

        "unique_object_counts": unique_counts,

        "upward_count": vehicle_count_up,

        "downward_count": vehicle_count_down,

        "vehicle_count": vehicle_count,

        "output_path": output_path,

        "video_duration_seconds": video_duration_seconds,

        "processed_frames": processed_frames,

        "upward_class_counts": upward_counts,

        "downward_class_counts": downward_counts,

        "total_class_counts": total_class_counts,

        "class_percentages": class_percentages,

        "upward_percentage": upward_percentage,

        "downward_percentage": downward_percentage,

        "dominant_direction": dominant_direction,

        "traffic_difference": traffic_difference,

        "most_common_vehicle": most_common_vehicle,

        "most_common_count": most_common_count,

        "most_common_percentage": most_common_percentage

    }


# ==========================================
# RUN VEHICLE COUNTING SYSTEM
# ==========================================

if __name__ == "__main__":

    results = detect_objects_in_video(
        "sample_video5.mp4"
    )

    print("\nObject Detection Counts:")

    print(results["object_counts"])

    print("\nUnique Object Counts:")

    print(results["unique_object_counts"])

    print("\nUpward Vehicle Count:")

    print(results["upward_count"])

    print("\nDownward Vehicle Count:")

    print(results["downward_count"])

    print("\nTotal Vehicles Crossed:")

    print(results["vehicle_count"])

    print("\nVideo Duration:")

    print(results["video_duration_seconds"])

    print("\nOutput Video:")

    print(results["output_path"])

    print("\nUpward Class Vehicle Count:")

    print(results["upward_class_counts"])

    print("\nDownward Class Vehicle Count:")

    print(results["downward_class_counts"])
