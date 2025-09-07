import cv2
from ultralytics import YOLO
import easyocr

# Load the YOLOv8 model for vehicle detection
vehicle_model = YOLO('yolov8n.pt')

# Load the EasyOCR reader for license plate recognition
print("Loading EasyOCR reader...")
reader = easyocr.Reader(['en'])
print("✅ EasyOCR reader loaded successfully")

# Open the video file
video_path = 'videos/EMER250905-191746F.TS'
print(f"Attempting to open video: {video_path}")
cap = cv2.VideoCapture(video_path)

# Check if video file exists and is readable
if not cap.isOpened():
    print(f"❌ Video file '{video_path}' not found or cannot be opened.")
    print("Trying webcam as fallback...")
    cap = cv2.VideoCapture(0)  # Use webcam as fallback
    if cap.isOpened():
        print("✅ Webcam opened successfully")
    else:
        print("❌ Failed to open webcam")
        exit(1)
else:
    # Get video properties to confirm it's working
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"✅ Video opened successfully!")
    print(f"   📁 File: {video_path}")
    print(f"   📐 Resolution: {width}x{height}")
    print(f"   🎬 FPS: {fps:.2f}")
    print(f"   ⏱️  Duration: {duration:.2f} seconds")
    print(f"   🖼️  Total frames: {frame_count}")
    print("Press 'q' to quit the video window")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run vehicle detection on the frame
    vehicle_results = vehicle_model(frame)

    # Iterate over detected vehicles
    for result in vehicle_results[0].boxes.data:
        x1, y1, x2, y2, score, class_id = result
        # Process only if the detected object is a car, truck, or bus with high confidence
        if score > 0.5 and vehicle_model.names[int(class_id)] in ['car', 'truck', 'bus']:
            # Crop the vehicle region of interest (ROI)
            vehicle_roi = frame[int(y1):int(y2), int(x1):int(x2)]
            
            # Skip if ROI is too small
            if vehicle_roi.shape[0] < 20 or vehicle_roi.shape[1] < 20:
                continue

            try:
                # Detect text in the vehicle ROI using EasyOCR
                text_results = reader.readtext(vehicle_roi)

                # Iterate over the text results found
                for (bbox, text, prob) in text_results:
                    # Only process text with high confidence
                    if prob > 0.3:
                        # Draw a bounding box around the text
                        # Note: bbox coordinates are relative to the vehicle_roi
                        (tl, tr, br, bl) = bbox
                        tl = (int(tl[0]), int(tl[1]))
                        br = (int(br[0]), int(br[1]))
                        cv2.rectangle(vehicle_roi, tl, br, (0, 255, 0), 2)

                        # Put the recognized text above the bounding box
                        cv2.putText(vehicle_roi, text, (tl[0], tl[1] - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
                        # Print detected text to console
                        print(f"Detected text: '{text}' (confidence: {prob:.2f})")
            except Exception as e:
                # Skip if OCR fails on this ROI
                continue

    # Draw the vehicle bounding boxes and labels on the frame
    annotated_frame = vehicle_results[0].plot()

    # Display the annotated frame
    cv2.imshow('License Plate Recognition', annotated_frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
