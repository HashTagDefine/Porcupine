import cv2

# Initialize the camera (0 is the default webcam)
cap = cv2.VideoCapture(0)

while True:
    # Read a frame from the camera
    ret, frame = cap.read()
    
    # Check if frame was captured successfully
    if not ret:
        break
    
    # Display the frame in a window
    cv2.imshow('Camera Feed', frame)
    
    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources and close windows
cap.release()
cv2.destroyAllWindows()   