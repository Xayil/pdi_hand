import cv2 as cv
import numpy as np
import mediapipe as mp
import joblib
import time
import os

# Cargar el modelo y el escalador
model = joblib.load('hand_sign_modelt.pkl')
scaler = joblib.load('scalert.pkl')

# Cargar imágenes desde la carpeta
image_folder = "img"
images = [cv.imread(os.path.join(image_folder, img)) for img in os.listdir(image_folder) if img.endswith(('png', 'jpg', 'jpeg'))]
image_labels = ["messi5", "right", "starry_night"]

window_positions = [(100, 100), (600, 100), (100, 500)]

for idx, img in enumerate(images):
    cv.imshow(f"{image_labels[idx]}", img)
    cv.moveWindow(f"{image_labels[idx]}", window_positions[idx][0], window_positions[idx][1])

mp_drawing = mp.solutions.drawing_utils
mphands = mp.solutions.hands

cap = cv.VideoCapture(0)
hands = mphands.Hands()

print("Instrucciones:")
print("1. El programa mostrará un contador para realizar la seña.")
print("2. Coloca tu mano frente a la cámara para seleccionar una imagen.")
print("3. La imagen seleccionada se mostrará en una ventana.")
print("4. Luego podrás aplicar un filtro usando lengua de señas.")
print("5. Presiona 'q' para salir.")

# Mapa de señas a las imágenes
sign_to_image = {
    'ader': 0,
    'aizq': 1,
    'bder': 2
}

# Mapa de señas a los filtros
sign_to_filter = {
    'ader': 'bw',
    'aizq': 'green',
    'bder': 'red',
    'bizar': 'blue',
    'cder': 'negative',
    'cizq': 'threshold',
    'dder': 'log',
    'dizq': 'gamma',
    'eder': 'equalize',
    'eizq': 'equalize_focus',
    'fder': 'average_filter',
    'fizq': 'median_filter',
    'gder': 'gradient_filter'
}

# Bandera para controlar si la ventana ya fue creada
image_window_created = False
selected_image = None 

def apply_filter(image, filter_type):
    if filter_type == 'bw':
        return cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    elif filter_type == 'red':
        image[:, :, 1] = 0
        image[:, :, 2] = 0
        return image
    elif filter_type == 'green':
        image[:, :, 0] = 0
        image[:, :, 2] = 0
        return image
    elif filter_type == 'blue':
        image[:, :, 0] = 0
        image[:, :, 1] = 0
        return image
    elif filter_type == 'negative':
        return cv.bitwise_not(image)
    elif filter_type == 'threshold':
        _, image = cv.threshold(image, 128, 255, cv.THRESH_BINARY)
        return image
    elif filter_type == 'log':
        image = np.log1p(image)
        return cv.normalize(image, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    elif filter_type == 'gamma':
        gamma = 2.0
        lookup_table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
        return cv.LUT(image, lookup_table)
    elif filter_type == 'equalize':
        return cv.equalizeHist(cv.cvtColor(image, cv.COLOR_BGR2GRAY))
    elif filter_type == 'equalize_focus':
        height, width = image.shape[:2]
        center = (height // 2, width // 2)
        size = 100
        image_center = image[center[0] - size:center[0] + size, center[1] - size:center[1] + size]
        image_center = cv.equalizeHist(cv.cvtColor(image_center, cv.COLOR_BGR2GRAY))
        image[center[0] - size:center[0] + size, center[1] - size:center[1] + size] = cv.cvtColor(image_center, cv.COLOR_GRAY2BGR)
        return image
    elif filter_type == 'average_filter':
        return cv.blur(image, (5, 5))
    elif filter_type == 'median_filter':
        return cv.medianBlur(image, 5)
    elif filter_type == 'gradient_filter':
        grad_x = cv.Sobel(image, cv.CV_64F, 1, 0, ksize=3)
        grad_y = cv.Sobel(image, cv.CV_64F, 0, 1, ksize=3)
        grad = cv.magnitude(grad_x, grad_y)
        return cv.normalize(grad, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    return image

while True:
    print("Prepárate para realizar la seña...")
    for i in range(3, 0, -1):
        print(f"Captura en {i} segundos...")
        time.sleep(1)

    print("Capturando la seña...")

    data, image = cap.read()
    image = cv.cvtColor(cv.flip(image, 1), cv.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv.cvtColor(image, cv.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            hand_data = []
            for landmark in hand_landmarks.landmark:
                hand_data.extend([landmark.x, landmark.y, landmark.z])

            hand_data_scaled = scaler.transform([hand_data])

            prediction = model.predict(hand_data_scaled)[0]
            print(f"Predicción: {prediction}")

            if prediction in sign_to_image:
                selected_image_idx = sign_to_image[prediction]
                print(f"Mostrando {image_labels[selected_image_idx]}")

                if not image_window_created:
                    selected_image = images[selected_image_idx]
                    cv.imshow("Imagen Seleccionada", selected_image)
                    cv.moveWindow("Imagen Seleccionada", 400, 300)
                    image_window_created = True
                else:
                    cv.imshow("Imagen Seleccionada", selected_image)

            if prediction in sign_to_filter:
                filter_type = sign_to_filter[prediction]
                filtered_image = apply_filter(selected_image, filter_type)

                cv.imshow("Imagen Filtrada", filtered_image)
                print(f"Filtro aplicado: {filter_type}")

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()