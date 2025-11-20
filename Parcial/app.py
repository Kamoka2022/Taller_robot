import cv2
import mediapipe as mp
import numpy as np
import pygame
import sys
import os

# --- CONFIGURACIÓN ---
ANCHO_ROBOT, ALTO_ROBOT = 600, 600
SMOOTHING_FACTOR = 0.7  # Suavizado de movimientos

# --- IMPORTANTE: NOMBRE DEL VIDEO ---
# Asegúrate de que este archivo esté en la carpeta de tu proyecto
NOMBRE_DEL_VIDEO = "video_prueba.mp4" 

# Inicializar MediaPipe
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Inicializar Pygame
pygame.init()
screen_robot = pygame.display.set_mode((ANCHO_ROBOT, ALTO_ROBOT))
pygame.display.set_caption("Pantalla del Robot (Parcial)")

# Diccionario para imágenes
imagenes_robot = {}

def cargar_imagenes():
    """Carga todas las imágenes de la carpeta robot/"""
    lista_nombres = [
        "ambos_abajo", "ambos_arriba", "ambos_extendida",
        "derecha_arriba_izq_abajo", "derecha_arriba_izq_extendida",
        "derecha_extendida_izq_abajo",
        "izquierda_arriba_der_abajo", "izquierda_arriba_der_extendida",
        "izquierda_extendida_der_abajo"
    ]
    
    font = pygame.font.SysFont("Arial", 20)
    
    for nombre in lista_nombres:
        path = os.path.join("robot", f"{nombre}.png")
        try:
            if not os.path.exists(path):
                print(f"ADVERTENCIA: No se encontró {path}")
                # Crear cuadro rojo si falta imagen
                surf = pygame.Surface((ANCHO_ROBOT, ALTO_ROBOT))
                surf.fill((100, 0, 0))
                text = font.render(f"FALTA: {nombre}", True, (255,255,255))
                surf.blit(text, (50, 300))
                imagenes_robot[nombre] = surf
            else:
                img = pygame.image.load(path)
                img = pygame.transform.scale(img, (ANCHO_ROBOT, ALTO_ROBOT))
                imagenes_robot[nombre] = img
        except Exception as e:
            print(f"Error cargando {path}: {e}")

def calcular_angulo(a, b, c):
    """Calcula ángulo entre hombro, codo y muñeca"""
    a = np.array(a) # Hombro
    b = np.array(b) # Codo
    c = np.array(c) # Muñeca
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return angle

class DetectorDePose:
    def __init__(self):
        self.prev_angle_l = 0
        self.prev_angle_r = 0

    def detectar_estado_brazo(self, landmarks, lado="izquierdo"):
        """Logica principal para determinar ARRIBA, ABAJO o EXTENDIDA"""
        if lado == "izquierdo":
            idx_hombro, idx_codo, idx_muneca, idx_cadera = 11, 13, 15, 23
        else:
            idx_hombro, idx_codo, idx_muneca, idx_cadera = 12, 14, 16, 24

        hombro = [landmarks[idx_hombro].x, landmarks[idx_hombro].y]
        codo = [landmarks[idx_codo].x, landmarks[idx_codo].y]
        muneca = [landmarks[idx_muneca].x, landmarks[idx_muneca].y]
        cadera = [landmarks[idx_cadera].x, landmarks[idx_cadera].y]

        # 1. Calcular ángulo
        angulo = calcular_angulo(hombro, codo, muneca)
        
        # Suavizado (Smoothing) para evitar parpadeos
        if lado == "izquierdo":
            angulo = SMOOTHING_FACTOR * angulo + (1 - SMOOTHING_FACTOR) * self.prev_angle_l
            self.prev_angle_l = angulo
        else:
            angulo = SMOOTHING_FACTOR * angulo + (1 - SMOOTHING_FACTOR) * self.prev_angle_r
            self.prev_angle_r = angulo

        # 2. Determinar Estado
        # En MediaPipe Y crece hacia abajo (0 es techo, 1 es piso)
        estado = "abajo"
        
        # Tolerancias
        nivel_hombro = hombro[1]
        
        # Lógica:
        # Si muñeca está más arriba (menor Y) que el hombro -> ARRIBA
        if muneca[1] < (nivel_hombro - 0.15): # 0.15 es margen
            estado = "arriba"
        
        # Si muñeca está a la altura del hombro Y el brazo está recto -> EXTENDIDA
        elif (nivel_hombro - 0.15) < muneca[1] < (nivel_hombro + 0.2) and angulo > 140:
            estado = "extendida"
        
        # Si no, asumimos ABAJO
        else:
            estado = "abajo"

        return estado, angulo

def main():
    # Cargar imágenes del robot
    cargar_imagenes()

    # Intentar abrir el video
    if not os.path.exists(NOMBRE_DEL_VIDEO):
        print(f"ERROR: No se encuentra el archivo '{NOMBRE_DEL_VIDEO}' en la carpeta.")
        print("Por favor coloca el video en la carpeta o cambia el nombre en el código.")
        return

    cap = cv2.VideoCapture(NOMBRE_DEL_VIDEO)
    detector = DetectorDePose()
    
    print(f"Iniciando lectura de video: {NOMBRE_DEL_VIDEO}")

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            # 1. Eventos de Pygame (Salir)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    cap.release()
                    cv2.destroyAllWindows()
                    pygame.quit()
                    sys.exit()

            # 2. Leer Frame de Video
            ret, frame = cap.read()
            
            if not ret:
                # SI EL VIDEO TERMINA, REINICIAR (LOOP)
                print("Video terminado, reiniciando...")
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # Redimensionar para que no sea gigante
            frame = cv2.resize(frame, (800, 600))

            # 3. Detección MediaPipe
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            estado_izq = "abajo"
            estado_der = "abajo"
            ang_izq, ang_der = 0, 0

            if results.pose_landmarks:
                landmarks = results.pose_landmarks.landmark
                
                # Detectar
                estado_izq, ang_izq = detector.detectar_estado_brazo(landmarks, "izquierdo")
                estado_der, ang_der = detector.detectar_estado_brazo(landmarks, "derecho")

                # Dibujar esqueleto
                mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                
                # Mostrar datos en pantalla (Overlay)
                cv2.putText(image, f"I: {estado_izq} ({int(ang_izq)} deg)", (10, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(image, f"D: {estado_der} ({int(ang_der)} deg)", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # 4. Seleccionar Imagen del Robot
            # Lógica de nombres: derecha_ESTADO_izq_ESTADO
            nombre_imagen = "ambos_abajo" # Default

            if estado_izq == estado_der:
                nombre_imagen = f"ambos_{estado_izq}"
            else:
                # Probamos combinación 1
                nombre_try_1 = f"derecha_{estado_der}_izq_{estado_izq}"
                # Probamos combinación 2 (por si los nombres están invertidos)
                nombre_try_2 = f"izquierda_{estado_izq}_der_{estado_der}"
                
                if nombre_try_1 in imagenes_robot:
                    nombre_imagen = nombre_try_1
                elif nombre_try_2 in imagenes_robot:
                    nombre_imagen = nombre_try_2
                else:
                    # Si no encuentra la combinación exacta, usa una genérica o mantén la anterior
                    pass

            # 5. Renderizar Robot (Ventana Derecha)
            screen_robot.fill((255, 255, 255)) # Fondo blanco
            if nombre_imagen in imagenes_robot:
                screen_robot.blit(imagenes_robot[nombre_imagen], (0,0))
            else:
                # Fallback visual si falta imagen
                screen_robot.fill((0,0,0))
            
            pygame.display.flip()

            # 6. Mostrar Video (Ventana Izquierda)
            cv2.imshow('Detector de Poses (Examen)', image)

            # Control de velocidad (30ms = ~30fps). 'q' para salir.
            if cv2.waitKey(30) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    pygame.quit()

if __name__ == "__main__":
    main()