#!/usr/bin/env python3
"""
Sistema completo de detección y análisis emocional en grupos
Convertido desde notebook Jupyter a script Python

Emociones detectadas: Ira, Desprecio, Disgusto, Miedo, Felicidad, Tristeza, Sorpresa
"""

import os
import sys
import urllib.request
from pathlib import Path
import threading
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
import cv2
import numpy as np
import gradio as gr

# Configuración global
MODELS_DIR = Path("redes_entrenadas")
INFERENCE_MODELS_DIR = Path("models_inference")  # Directorio alternativo
class_names = ["Ira", "Desprecio", "Disgusto", "Miedo", "Felicidad", "Tristeza", "Sorpresa"]

def verificar_instalaciones():
    """Verificar que todas las dependencias estén instaladas"""
    print("✓ Paquetes verificados:")
    print(f"   • Python: {sys.version.split()[0]}")
    print(f"   • PyTorch: {torch.__version__}")
    print(f"   • OpenCV: {cv2.__version__}")
    print(f"   • Gradio: {gr.__version__}")
    print(f"   • NumPy: {np.__version__}")

    # Verificar GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        print(f"\n✓ GPU detectada: {torch.cuda.get_device_name(0)}")
    else:
        print(f"\n⚠ Usando CPU (puede ser lento para tiempo real)")
    print(f"   Dispositivo: {device}")
    return device

def descargar_modelos_opencv():
    """Descargar modelos de OpenCV necesarios"""
    models_dir = Path("opencv_models")
    models_dir.mkdir(exist_ok=True)

    print("Descargando modelos de OpenCV...")

    models_to_download = {
        "haarcascade_frontalface_default.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
        "lbfmodel.yaml": "https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml"
    }

    for filename, url in models_to_download.items():
        filepath = models_dir / filename
        if not filepath.exists():
            try:
                print(f"  Descargando {filename}...")
                urllib.request.urlretrieve(url, filepath)
                print(f"  ✓ {filename} descargado")
            except Exception as e:
                print(f"  ✗ Error descargando {filename}: {e}")
        else:
            print(f"  ✓ {filename} ya existe")

    print("✓ Modelos de OpenCV listos\n")

# =============================================================================
# MÓDULO CBAM (Convolutional Block Attention Module)
# =============================================================================

class CBAM(nn.Module):
    """Módulo de atención canal-espacial"""
    
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        
        # Atención de canal
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        
        # Atención espacial
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        ca = self.channel_att(x)
        x = x * ca
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_att(sa)
        return x * sa

# =============================================================================
# MODELO 1: CNN-10 (Red de 10 capas)
# =============================================================================

class CNN10(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(CNN10, self).__init__()
        self.name = "CNN-10"
        
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate/3),
            
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate/3),
            
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate/3),
            
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate/3),
            
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# =============================================================================
# MODELO 2: CBAM-4CNN (CNN con atención CBAM)
# =============================================================================

class CBAM4CNN(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(CBAM4CNN, self).__init__()
        self.name = "CBAM-4CNN"
        
        self.conv1 = nn.Conv2d(1, 64, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.cbam1 = CBAM(64)
        self.pool1 = nn.MaxPool2d(2)
        self.drop1 = nn.Dropout2d(0.1)
        
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.cbam2 = CBAM(128)
        self.pool2 = nn.MaxPool2d(2)
        self.drop2 = nn.Dropout2d(0.1)
        
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.cbam3 = CBAM(256)
        self.pool3 = nn.MaxPool2d(2)
        self.drop3 = nn.Dropout2d(0.1)
        
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.cbam4 = CBAM(256)
        self.pool4 = nn.AdaptiveAvgPool2d((1, 1))
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.pool1(self.drop1(self.cbam1(F.relu(self.bn1(self.conv1(x))))))
        x = self.pool2(self.drop2(self.cbam2(F.relu(self.bn2(self.conv2(x))))))
        x = self.pool3(self.drop3(self.cbam3(F.relu(self.bn3(self.conv3(x))))))
        x = self.pool4(self.cbam4(F.relu(self.bn4(self.conv4(x)))))
        x = self.classifier(x)
        return x

# =============================================================================
# MODELO 3: ResNet50-CBAM-3DCNN
# =============================================================================

class ResNet50CBAM3D(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(ResNet50CBAM3D, self).__init__()
        self.name = "ResNet50-CBAM-3DCNN"
        
        resnet = models.resnet50(pretrained=False)
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        
        self.cbam = CBAM(2048)
        self.conv_reduce = nn.Conv2d(2048, 256, kernel_size=1)
        
        self.conv3d_blocks = nn.Sequential(
            nn.Conv3d(256, 128, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.cbam(x)
        x = self.conv_reduce(x)
        x = x.unsqueeze(2)
        x = self.conv3d_blocks(x)
        x = self.classifier(x)
        return x

# =============================================================================
# MODELO 4: SCAN (Spatial-Channel Attention Network)
# =============================================================================

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv(x))

class ChannelAttention(nn.Module):
    def __init__(self, channels, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // ratio, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // ratio, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))

class SCANBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()
    
    def forward(self, x):
        x = self.conv(x)
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

class SCAN(nn.Module):
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super().__init__()
        self.name = "SCAN"
        
        self.features = nn.Sequential(
            SCANBlock(1, 64),
            nn.MaxPool2d(2),
            SCANBlock(64, 128),
            nn.MaxPool2d(2),
            SCANBlock(128, 256),
            nn.MaxPool2d(2),
            SCANBlock(256, 512),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def cargar_modelos(models_dir, device):
    """Carga los 4 modelos entrenados"""
    modelos = {}
    
    arquitecturas = {
        "CNN-10": CNN10(num_classes=7),
        "CBAM-4CNN": CBAM4CNN(num_classes=7),
        "ResNet50-CBAM-3DCNN": ResNet50CBAM3D(num_classes=7),
        "SCAN": SCAN(num_classes=7)
    }
    
    print("Cargando modelos entrenados...")

    for nombre_modelo, modelo in arquitecturas.items():
        # Buscar primero en el directorio principal
        model_files = list(models_dir.glob(f"{nombre_modelo}_complete_*.pth"))
        
        # Si no se encuentra, buscar en directorio de inferencia
        if not model_files:
            model_files = list(INFERENCE_MODELS_DIR.glob(f"*{nombre_modelo}*.pth"))
        
        # También buscar modelos de inferencia por dataset
        if not model_files:
            inference_patterns = ["CK+", "AffectNet", "FER2013", "FER2013Plus", "FERPlus", "Emotic"]
            for pattern in inference_patterns:
                potential_files = list(INFERENCE_MODELS_DIR.glob(f"{pattern}_emotion_model_inference.pth"))
                if potential_files:
                    model_files = potential_files
                    break
        
        if not model_files:
            print(f"   ⚠ {nombre_modelo}: No encontrado")
            continue    
        
        model_path = model_files[0]
        
        try:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    modelo.load_state_dict(checkpoint['model_state_dict'])
                elif 'state_dict' in checkpoint:
                    modelo.load_state_dict(checkpoint['state_dict'])
                else:
                    modelo.load_state_dict(checkpoint)
            else:
                modelo.load_state_dict(checkpoint)
            
            modelo.to(device)
            modelo.eval()
            
            modelos[nombre_modelo] = modelo
            print(f"   ✓ {nombre_modelo}: Cargado desde {model_path.name}")
            
        except Exception as e:
            print(f"   ✗ {nombre_modelo}: Error - {str(e)}")
            # Intentar cargar como modelo de inferencia genérico
            try:
                modelo_generico = CNN10(num_classes=7)  # Usar CNN-10 como respaldo
                modelo_generico.load_state_dict(torch.load(model_path, map_location=device, weights_only=False))
                modelo_generico.to(device)
                modelo_generico.eval()
                modelos[nombre_modelo] = modelo_generico
                print(f"   ✓ {nombre_modelo}: Cargado como modelo genérico desde {model_path.name}")
            except:
                print(f"   ✗ {nombre_modelo}: Error en carga genérica")
    
    if not modelos:
        raise ValueError(f"\n✗ No se pudo cargar ningún modelo desde {models_dir} o {INFERENCE_MODELS_DIR}")
    
    print(f"\n✓ {len(modelos)}/{len(arquitecturas)} modelos cargados correctamente")
    return modelos

class DetectorRostros:
    """Detector de rostros con landmarks usando OpenCV"""
    
    def __init__(self):
        cascade_path = "opencv_models/haarcascade_frontalface_default.xml"
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
        landmark_path = "opencv_models/lbfmodel.yaml"
        self.facemark = cv2.face.createFacemarkLBF()
        self.facemark.loadModel(landmark_path)
        
        self.person_colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
            (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0),
            (0, 128, 255), (128, 128, 0)
        ]
        
        print("✓ Detector de rostros y landmarks inicializado")
    
    def detectar_rostros_landmarks(self, imagen):
        """Detecta rostros y sus landmarks en una imagen"""
        gray = cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, 
            minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        if len(faces) == 0:
            return []
        
        ok, landmarks = self.facemark.fit(gray, faces)
        
        resultados = []
        for idx, (x, y, w, h) in enumerate(faces):
            color = self.person_colors[idx % len(self.person_colors)]
            face_landmarks = None
            if ok and idx < len(landmarks):
                face_landmarks = landmarks[idx][0]
            
            resultados.append({
                'bbox': (x, y, w, h),
                'landmarks': face_landmarks,
                'color': color,
                'person_id': idx + 1
            })
        
        return resultados

class PredictorEmociones:
    """Predictor de emociones con múltiples modelos"""
    
    def __init__(self, modelos, transform, class_names, device):
        self.modelos = modelos
        self.transform = transform
        self.class_names = class_names
        self.device = device
        self.modelo_seleccionado = "Ensemble (Todos)"  # Modelo por defecto
        
        print(f"✓ Predictor inicializado con {len(modelos)} modelos")
        print(f"  Modelos disponibles: {list(modelos.keys())}")
    
    def cambiar_modelo(self, nombre_modelo):
        """Cambia el modelo actualmente seleccionado"""
        if nombre_modelo == "Ensemble (Todos)" or nombre_modelo in self.modelos:
            self.modelo_seleccionado = nombre_modelo
            print(f"Modelo cambiado a: {nombre_modelo}")
        else:
            print(f"⚠ Modelo '{nombre_modelo}' no disponible")
    
    def predecir_emocion(self, rostro_crop):
        """Predice la emoción usando el modelo seleccionado o ensemble"""
        try:
            rostro_tensor = self.transform(rostro_crop).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                if self.modelo_seleccionado == "Ensemble (Todos)":
                    # Usar todos los modelos (comportamiento original)
                    return self._predecir_ensemble(rostro_tensor)
                else:
                    # Usar solo el modelo seleccionado
                    return self._predecir_modelo_individual(rostro_tensor, self.modelo_seleccionado)
            
        except Exception as e:
            print(f"Error en predicción: {e}")
            return {
                'emocion': 'Error',
                'confianza': 0.0,
                'distribucion': {},
                'modelo_usado': self.modelo_seleccionado
            }
    
    def _predecir_ensemble(self, rostro_tensor):
        """Predice usando todos los modelos (ensemble)"""
        predicciones_modelos = {}
        probabilidades_acumuladas = torch.zeros(len(self.class_names)).to(self.device)
        
        for nombre_modelo, modelo in self.modelos.items():
            salida = modelo(rostro_tensor)
            probs = F.softmax(salida, dim=1)[0]
            
            predicciones_modelos[nombre_modelo] = {
                'emocion': self.class_names[probs.argmax().item()],
                'confianza': probs.max().item()
            }
            
            probabilidades_acumuladas += probs
        
        probabilidades_promedio = probabilidades_acumuladas / len(self.modelos)
        emocion_final = self.class_names[probabilidades_promedio.argmax().item()]
        confianza_final = probabilidades_promedio.max().item()
        
        distribucion = {self.class_names[i]: probabilidades_promedio[i].item() 
                      for i in range(len(self.class_names))}
        
        return {
            'emocion': emocion_final,
            'confianza': confianza_final,
            'distribucion': distribucion,
            'modelo_usado': 'Ensemble (Todos)',
            'modelos_individuales': predicciones_modelos
        }
    
    def _predecir_modelo_individual(self, rostro_tensor, nombre_modelo):
        """Predice usando un modelo individual"""
        modelo = self.modelos[nombre_modelo]
        salida = modelo(rostro_tensor)
        probs = F.softmax(salida, dim=1)[0]
        
        emocion = self.class_names[probs.argmax().item()]
        confianza = probs.max().item()
        
        distribucion = {self.class_names[i]: probs[i].item() 
                      for i in range(len(self.class_names))}
        
        return {
            'emocion': emocion,
            'confianza': confianza,
            'distribucion': distribucion,
            'modelo_usado': nombre_modelo
        }

def dibujar_resultados(imagen, detecciones_rostros, predicciones, modelo_usado=""):
    """Dibuja rostros, landmarks y emociones en la imagen"""
    imagen_anotada = imagen.copy()
    
    for deteccion, prediccion in zip(detecciones_rostros, predicciones):
        x, y, w, h = deteccion['bbox']
        color = deteccion['color']
        person_id = deteccion['person_id']
        landmarks = deteccion['landmarks']
        
        cv2.rectangle(imagen_anotada, (x, y), (x + w, y + h), color, 3)
        
        if landmarks is not None:
            for (lx, ly) in landmarks:
                cv2.circle(imagen_anotada, (int(lx), int(ly)), 1, color, -1)
        
        emocion = prediccion['emocion']
        confianza = prediccion['confianza']
        
        label_persona = f"Persona {person_id}"
        cv2.putText(imagen_anotada, label_persona, (x, y - 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        label_emocion = f"{emocion} ({confianza*100:.1f}%)"
        cv2.putText(imagen_anotada, label_emocion, (x, y - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    
    # Información general
    info_text = f"Rostros: {len(detecciones_rostros)}"
    cv2.putText(imagen_anotada, info_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    # Mostrar modelo usado
    if modelo_usado:
        modelo_texto = f"Modelo: {modelo_usado}"
        cv2.putText(imagen_anotada, modelo_texto, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return imagen_anotada

def comprimir_frame(frame, calidad=35):
    """Sin compresión — calidad completa para uso local/Docker"""
    return frame

def procesar_frame(frame, detector, predictor):
    """Pipeline principal que procesa cada frame"""
    if frame is None:
        return None
    
    try:
        # Reducir resolución para acelerar detección
        h, w = frame.shape[:2]
        if w > 640:
            escala = 640 / w
            frame = cv2.resize(frame, (640, int(h * escala)))

        detecciones = detector.detectar_rostros_landmarks(frame)
        
        if not detecciones:
            resultado = frame.copy()
            cv2.putText(resultado, "No se detectaron rostros", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # Mostrar modelo actual incluso sin rostros
            cv2.putText(resultado, f"Modelo: {predictor.modelo_seleccionado}", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return comprimir_frame(resultado)
        
        predicciones = []
        modelo_usado = ""
        
        for deteccion in detecciones:
            x, y, w, h = deteccion['bbox']
            
            margen = 10
            x1 = max(0, x - margen)
            y1 = max(0, y - margen)
            x2 = min(frame.shape[1], x + w + margen)
            y2 = min(frame.shape[0], y + h + margen)
            
            rostro = frame[y1:y2, x1:x2]
            
            if rostro.size == 0:
                predicciones.append({'emocion': 'Error', 'confianza': 0.0, 'modelo_usado': ''})
                continue
            
            prediccion = predictor.predecir_emocion(rostro)
            predicciones.append(prediccion)
            
            # Guardar el modelo usado para mostrarlo
            if 'modelo_usado' in prediccion:
                modelo_usado = prediccion['modelo_usado']
        
        frame_anotado = dibujar_resultados(frame, detecciones, predicciones, modelo_usado)
        return comprimir_frame(frame_anotado)
        
    except Exception as e:
        print(f"Error procesando frame: {e}")
        resultado = frame.copy()
        cv2.putText(resultado, f"Error: {str(e)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return comprimir_frame(resultado)

def crear_interfaz(detector, predictor):
    """Crea la interfaz Gradio para detección en tiempo real"""

    # Lock: si el modelo está ocupado, descarta el frame nuevo en lugar de acumularlo
    _lock = threading.Lock()
    _ultimo_resultado = [None]

    def procesar_video(frame, modelo_seleccionado):
        if frame is None:
            return _ultimo_resultado[0]
        if modelo_seleccionado != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_seleccionado)
        if not _lock.acquire(blocking=False):
            return _ultimo_resultado[0]  # ocupado → devolver último frame
        try:
            resultado = procesar_frame(frame, detector, predictor)
            _ultimo_resultado[0] = resultado
            return resultado
        finally:
            _lock.release()
    
    with gr.Blocks(title="Detección de Emociones en Grupos", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # Sistema de Detección de Emociones en Tiempo Real
        
        ### Emociones detectadas:
        **Ira, Desprecio, Disgusto, Miedo, Felicidad, Tristeza, Sorpresa**
        """)
        
        with gr.Row():
            input_video = gr.Image(
                sources=["webcam"],
                streaming=True,
                label="Cámara en vivo",
            )
            
            output_video = gr.Image(
                label="Detección de Emociones"
            )
        
        # Selector de modelo debajo de las cámaras
        modelo_dropdown = gr.Dropdown(
            choices=["Ensemble (Todos)", "CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
            value="Ensemble (Todos)",
            label="Seleccionar Modelo de IA"
        )
        
        input_video.stream(
            fn=procesar_video,
            inputs=[input_video, modelo_dropdown],
            outputs=[output_video],
            time_limit=60,
            stream_every=0.033  # ~30 FPS
        )
    
    return demo

def main():
    """Función principal"""
    print("Iniciando Sistema de Detección de Emociones en Tiempo Real")
    print("=" * 60)
    
    # 1. Verificar instalaciones
    device = verificar_instalaciones()
    
    # 2. Descargar modelos de OpenCV
    descargar_modelos_opencv()
    
    # 3. Preparar transformaciones
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    # 4. Cargar modelos entrenados
    try:
        modelos_cargados = cargar_modelos(MODELS_DIR, device)
    except Exception as e:
        print(f"\n✗ Error fatal: {e}")
        print("\n⚠ Asegúrate de que los modelos estén en: Modelos_CK+/redes_entrenadas/")
        print("   Nombres esperados: CNN-10_complete_*.pth, CBAM-4CNN_complete_*.pth, etc.")
        sys.exit(1)
    
    # 5. Inicializar componentes
    detector = DetectorRostros()
    predictor = PredictorEmociones(modelos_cargados, transform, class_names, device)
    
    # 6. Crear y lanzar interfaz
    print("\nIniciando aplicación Gradio...")
    demo = crear_interfaz(detector, predictor)
    
    # 7. Lanzar aplicación
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        root_path="",
        debug=True,
        show_error=True
    )
    
    print("""
╔══════════════════════════════════════════════════════════╗
║  APLICACIÓN INICIADA CORRECTAMENTE                       ║
╠══════════════════════════════════════════════════════════╣
║  Acceso local: http://localhost:7860                     ║
║  Para detener: Presiona Ctrl+C en la terminal            ║
╚══════════════════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    main()