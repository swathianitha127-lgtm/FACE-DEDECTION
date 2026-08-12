import cv2 

alg = "haarcascade_frontalface_default.xml" #initial algm

haar_cascade = cv2.CascadeClassifier(alg) # load algm

cam = cv2.VideoCapture(0) #cam id 

while True:
    _,img = cam.read()
    
    grayImg = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)#converting into gray scale
    
    face = haar_cascade.detectMultiScale(grayImg,1.3,4)
    
    for (x,y,w,h) in face: #face coordinates by passing algorithm 
        cv2.rectangle(img,(x,y),(x+w,y+h), (0,0,255),2)#rectangle box 
    cv2.imshow("FaceDetection",img) #op
    
    key = cv2.waitKey(10) #wait for 10 sec
    if key == 27: #esc key =27
        break
cam.release()
cv2.destroyAllWindows()
