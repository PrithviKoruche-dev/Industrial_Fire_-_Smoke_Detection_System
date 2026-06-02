import cv2
import numpy as np
import math
from ultralytics import YOLO

def main():
    # 1. Load YOLOv8 for human detection
    model = YOLO('yolov8n.pt')
    
    video_path = 'fire_video.mp4' 
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Could not open {video_path}")
        return

    # Setup Video Exporter to save the final portfolio asset
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    output_path = 'fire_safety_analysis.mp4'
    out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

    # Proximity threshold in pixels (adjust based on camera distance)
    SAFETY_DISTANCE_THRESHOLD = 150 

    print(f"Processing and Exporting to {output_path}... Press 'q' to exit.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # --- A. HSV FIRE DETECTION PATH ---
        blur = cv2.GaussianBlur(frame, (15, 15), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        
        # Fire color bounds
        lower_fire = np.array([10, 100, 200], dtype=np.uint8)
        upper_fire = np.array([25, 255, 255], dtype=np.uint8)
        fire_mask = cv2.inRange(hsv, lower_fire, upper_fire)
        
        contours, _ = cv2.findContours(fire_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        fire_boxes = []
        for contour in contours:
            if cv2.contourArea(contour) > 500:  
                fx, fy, fw, fh = cv2.boundingRect(contour)
                fire_boxes.append((fx, fy, fw, fh))
                # Draw the orange fire hazard box
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (0, 165, 255), 2)
                cv2.putText(frame, "FIRE", (fx, fy - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        # --- B. YOLO HUMAN DETECTION PATH ---
        # Run YOLO tracking filtered for people (class 0)
        results = model.track(frame, classes=[0], persist=True, conf=0.4, verbose=False)
        
        person_in_danger = False

        if results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            
            # If tracking IDs are available, grab them; otherwise use placeholders
            ids = results[0].boxes.id.cpu().numpy() if results[0].boxes.id is not None else range(len(boxes))

            for box, obj_id in zip(boxes, ids):
                px1, py1, px2, py2 = map(int, box)
                person_center_x = int((px1 + px2) / 2)
                person_center_y = int((py1 + py2) / 2)

                # Draw standard safe tracking boundary first (Green)
                box_color = (0, 255, 0)
                label = f"Worker ID: {int(obj_id)}"

                # --- C. PROXIMITY GEOMETRY LOGIC ---
                # Check distance between this person and every detected fire box
                for (fx, fy, fw, fh) in fire_boxes:
                    fire_center_x = int(fx + (fw / 2))
                    fire_center_y = int(fy + (fh / 2))

                    # Calculate Euclidean distance between centers
                    distance = math.sqrt((person_center_x - fire_center_x)**2 + (person_center_y - fire_center_y)**2)

                    if distance < SAFETY_DISTANCE_THRESHOLD:
                        person_in_danger = True
                        box_color = (0, 0, 255) # Switch box color to Red
                        label = f"WARNING: ID {int(obj_id)} TOO CLOSE"
                        # Draw a dashed or solid line connecting the person to the fire hazard
                        cv2.line(frame, (person_center_x, person_center_y), (fire_center_x, fire_center_y), (0, 0, 255), 2)

                cv2.rectangle(frame, (px1, py1), (px2, py2), box_color, 2)
                cv2.putText(frame, label, (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # --- D. DYNAMIC HUD ALERTS ---
        if len(fire_boxes) > 0:
            if person_in_danger:
                # Critical Red Banner
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 0, 255), -1)
                cv2.putText(frame, "CRITICAL EVACUATION: PERSONNEL IN HAZARD ZONE", (20, 40), 
                            cv2.FONT_HERSHEY_TRIPLEX, 0.9, (255, 255, 255), 2)
            else:
                # Caution Yellow Banner
                cv2.rectangle(frame, (0, 0), (frame.shape[1], 60), (0, 255, 255), -1)
                cv2.putText(frame, "WARNING: FIRE DETECTED - SECURE THE AREA", (20, 40), 
                            cv2.FONT_HERSHEY_TRIPLEX, 0.9, (0, 0, 0), 2)

        # Write frame to output file
        out.write(frame)

        # Display output feed
        cv2.imshow('Industrial Safety Analytics Pipeline', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Export complete! Check your folder for {output_path}")

if __name__ == '__main__':
    main()