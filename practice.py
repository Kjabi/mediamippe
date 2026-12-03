import mediapipe as mp
import cv2



cap=cv2.VideoCapture(0)

fcm=mp.solutions.face_mesh
mp_drawing_style=mp.solutions.drawing_utils
mp_style=mp.solutions.drawing_styles
mp_drawing_spec=mp_drawing_style.DrawingSpec(color=(0,255,0),thickness=1)
with fcm.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6

) as face_mesh:

    while cap.isOpened():
        sucess,image=cap.read()
        if not sucess:
            break
        result=face_mesh.process(image)

        if result.multi_face_landmarks:
            for face_landmarks in result.multi_face_landmarks:

                mp_drawing_style.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=fcm.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_style.get_default_face_mesh_tesselation_style()
                )
                mp_drawing_style.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=fcm.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_drawing_spec
                    
                )
                mp_drawing_style.draw_landmarks(
                    image=image,
                    landmark_list=face_landmarks,
                    connections=fcm.FACEMESH_CONTOURS,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=mp_style
                    .get_default_face_mesh_contours_style()
                )
                
        
        
        cv2.imshow("Face Regogonise",cv2.flip(image,1))

        if cv2.waitKey(100) & 0xFF ==ord("z"):
            break


cap.release()
cv2.destroyAllWindows()

