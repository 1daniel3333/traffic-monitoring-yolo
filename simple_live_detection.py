import cv2
from ultralytics import YOLO
import easyocr
import time

def main():
    # Load the YOLOv8 model for vehicle detection
    vehicle_model = YOLO('yolov8n.pt')

    # Load the EasyOCR reader for license plate recognition
    print("Loading EasyOCR reader...")
    reader = easyocr.Reader(['en'])
    print("✅ EasyOCR reader loaded successfully")

    # Try different video sources in order of preference
    video_sources = [
        # Try webcam first (most reliable)
        {"name": "Webcam", "source": 0, "type": "camera"},
        # Try different camera indices
        {"name": "Camera 1", "source": 1, "type": "camera"},
        {"name": "Camera 2", "source": 2, "type": "camera"},
    ]
    
    cap = None
    selected_source = None
    
    print("🔍 Searching for available video sources...")
    
    for source in video_sources:
        print(f"📹 Trying {source['name']}...")
        try:
            test_cap = cv2.VideoCapture(source['source'])
            if test_cap.isOpened():
                # Test if we can read a frame
                ret, frame = test_cap.read()
                if ret and frame is not None:
                    print(f"✅ {source['name']} is working!")
                    cap = test_cap
                    selected_source = source
                    break
                else:
                    test_cap.release()
            else:
                test_cap.release()
        except Exception as e:
            print(f"❌ {source['name']} failed: {e}")
            continue
    
    if cap is None:
        print("❌ No video sources available. Exiting...")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"✅ Video source opened successfully!")
    print(f"   📹 Source: {selected_source['name']}")
    print(f"   📐 Resolution: {width}x{height}")
    print(f"   🎬 FPS: {fps:.2f}")
    print("Press 'q' to quit, 's' to save current frame, 'r' to restart detection")

    frame_count = 0
    start_time = time.time()
    detection_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame. Retrying...")
            time.sleep(1)
            continue

        frame_count += 1
        
        # Run vehicle detection on the frame
        vehicle_results = vehicle_model(frame)
        current_detections = 0

        # Process detected vehicles for license plate recognition
        for result in vehicle_results[0].boxes.data:
            x1, y1, x2, y2, score, class_id = result
            # Process only if the detected object is a car, truck, or bus with high confidence
            if score > 0.5 and vehicle_model.names[int(class_id)] in ['car', 'truck', 'bus']:
                current_detections += 1
                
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
                            (tl, tr, br, bl) = bbox
                            tl = (int(tl[0]), int(tl[1]))
                            br = (int(br[0]), int(br[1]))
                            cv2.rectangle(vehicle_roi, tl, br, (0, 255, 0), 2)

                            # Put the recognized text above the bounding box
                            cv2.putText(vehicle_roi, text, (tl[0], tl[1] - 10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                            
                            # Print detected text to console
                            print(f"🚗 Vehicle {current_detections}: '{text}' (confidence: {prob:.2f})")
                            detection_count += 1
                except Exception as e:
                    # Skip if OCR fails on this ROI
                    continue

        # Draw the vehicle bounding boxes and labels on the frame
        annotated_frame = vehicle_results[0].plot()
        
        # Add frame info
        elapsed_time = time.time() - start_time
        actual_fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        cv2.putText(annotated_frame, f"FPS: {actual_fps:.1f} | Frame: {frame_count}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Source: {selected_source['name']}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated_frame, f"Detections: {detection_count}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Display the annotated frame
        cv2.imshow('Live License Plate Recognition', annotated_frame)

        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save current frame
            filename = f"captured_frame_{int(time.time())}.jpg"
            cv2.imwrite(filename, annotated_frame)
            print(f"📸 Frame saved as {filename}")
        elif key == ord('r'):
            # Reset detection count
            detection_count = 0
            print("🔄 Detection count reset")

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Live vehicle detection completed. Total detections: {detection_count}")

if __name__ == "__main__":
    main()
