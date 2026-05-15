import cv2 as cv
import mediapipe as mp
import pandas as pd

mp_drawing = mp.solutions.drawing_utils
mphands = mp.solutions.hands

cap = cv.VideoCapture(0)
hands = mphands.Hands()

# Lista para almacenar datos de las posiciones de las manos
data_collection = []
label = None 

print("Instrucciones:")
print("1. Presiona 'l' para introducir una etiqueta para la seña.")
print("2. Realiza la seña frente a la cámara.")
print("3. Presiona 's' para guardar las muestras etiquetadas.")
print("4. Presiona 'q' para salir.")

while True:
    data, image = cap.read()
    image = cv.cvtColor(cv.flip(image, 1), cv.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv.cvtColor(image, cv.COLOR_RGB2BGR)

    # Procesamiento y recolección de datos
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Extrae las coordenadas x, y, z de cada punto de referencia
            hand_data = []
            for landmark in hand_landmarks.landmark:
                hand_data.extend([landmark.x, landmark.y, landmark.z])
            if label is not None: 
                hand_data.append(label) 
                data_collection.append(hand_data)
            mp_drawing.draw_landmarks(image, hand_landmarks, mphands.HAND_CONNECTIONS)

    cv.imshow('Handtracker', image)
    
    if cv.waitKey(1) & 0xFF == ord('l'):
        print("Letra L presionada")
        label = input("Introduce la etiqueta para esta seña: ")
        print(f"Etiqueta actual: {label}")
    
    if cv.waitKey(1) & 0xFF == ord('s'):
        print("Letra s presionada")
        if len(data_collection) > 0:
            columns = [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + [f"z{i}" for i in range(21)] + ["label"]
            df = pd.DataFrame(data_collection, columns=columns)
            df.to_csv('sign_data.csv', mode='a', index=False, header=False)
            print(f"Datos guardados con la etiqueta: {label}")
            data_collection = [] 
        else:
            print("No hay datos para guardar.")
    
    if cv.waitKey(1) & 0xFF == ord('q'):
        print("Letra q presionada")
        break

cap.release()
cv.destroyAllWindows()
