from ultralytics import YOLO
import os
import cv2

model = YOLO("yolo26n.pt")

def detect_objects(image_path, confidence_threshold = 0.50):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image Not Found: {image_path}")
    
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("Confidence threshold must be between 0.0 and 1.0")
    
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read the image: {image_path}")
    results = model.track(
        image,
        persist = True,
        conf = confidence_threshold,
        save = True
    )

    result = results[0]

    object_counts = {}
    detections = []
    unique_objects = {}

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = result.names[class_id]
        confidence = float(box.conf[0])
        coordinates = box.xyxy[0].tolist()
        x1, y1, x2, y2 = map(int, coordinates)

        if box.id is None:
            continue
        
        track_id = int(box.id[0])
        
        if class_name not in unique_objects:
            unique_objects[class_name] = set()
        
        unique_objects[class_name].add(track_id)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
            )

        label = f"{class_name} {confidence:.2f}"
        cv2.putText(
            image,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        detections.append({
            "object" : class_name,
            "confidence" : round(confidence, 2),
            "bounding_box" : coordinates
        })

        object_counts[class_name] = object_counts.get(class_name, 0) + 1
    cv2.imwrite("outputs/annotated_image.jpg", image)
    os.makedirs("outputs", exist_ok=True)

    filename, extension = os.path.splitext(os.path.basename(image_path))

    output_path = os.path.join(
        "outputs",
        f"{filename}_annotated{extension}"
    )

    cv2.imwrite(output_path, image)

    print("Annotated image saved at:", output_path)

    unique_counts = {
        class_name: len(track_ids)
        for class_name, track_ids in unique_objects.items()
        }
    
    return {
        "object_counts" : object_counts,
        "unique_object_counts": unique_counts,
        "detections" : detections
        }
            

try:
    results = detect_objects("sample9.png", 0.50)
    print("Received Results:", results["object_counts"])
    print("All Detections:", results["detections"])
    print(results["unique_object_counts"])
except (FileNotFoundError, ValueError) as error:
    print("Error:", error)