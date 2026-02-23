import cv2

face_cascade_path = r"e:\Desktop\Programming\Python\FaceRecongnitionusingopencv\haarcascade_frontalface_default.xml"
faceCascade = cv2.CascadeClassifier(face_cascade_path)
video = cv2.VideoCapture(0)
while True:
    ret, image = video.read()
    # Use the full path so there is no guessing
    # image = cv2.imread(r"C:\Users\M C\Pictures\Camera Roll\WIN_20260221_13_48_18_Pro.jpg")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(
        gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30)
    )
    print("Found {0} Faces !".format(len(faces)))

    for x, y, w, h in faces:
        cv2.rectangle(image, (x, y), (x + w, y + w), (0, 255, 0), 2)
    cv2.imshow("Faces Found", image)
    #cv2.waitKey(0)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
video.release()
cv2.destroyAllWindows()
