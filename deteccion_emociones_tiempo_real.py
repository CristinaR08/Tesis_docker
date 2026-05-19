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
        self.modelo_seleccionado = "CNN-10"  # Modelo por defecto
        
        print(f"✓ Predictor inicializado con {len(modelos)} modelos")
        print(f"  Modelos disponibles: {list(modelos.keys())}")
    
    def cambiar_modelo(self, nombre_modelo):
        """Cambia el modelo actualmente seleccionado"""
        if nombre_modelo in self.modelos:
            self.modelo_seleccionado = nombre_modelo
            print(f"Modelo cambiado a: {nombre_modelo}")
        else:
            print(f"⚠ Modelo '{nombre_modelo}' no disponible")
    
    def predecir_emocion(self, rostro_crop):
        """Predice la emoción usando el modelo seleccionado"""
        try:
            rostro_tensor = self.transform(rostro_crop).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                return self._predecir_modelo_individual(rostro_tensor, self.modelo_seleccionado)
            
        except Exception as e:
            print(f"Error en predicción: {e}")
            return {
                'emocion': 'Error',
                'confianza': 0.0,
                'distribucion': {},
                'modelo_usado': self.modelo_seleccionado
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
    """
    Dibuja rectángulos, etiquetas P1/P2... y landmarks sobre cada rostro.
    Cabecera superior semitransparente con conteo y modelo activo.
    El panel de resultados detallado se muestra como componente independiente en Gradio.
    """
    img = imagen.copy()
    h_img, w_img = img.shape[:2]
    n = len(detecciones_rostros)

    # 1. Rectángulos, etiquetas y landmarks
    for deteccion, prediccion in zip(detecciones_rostros, predicciones):
        x, y, w, h = deteccion['bbox']
        color = deteccion['color']
        pid   = deteccion['person_id']
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = f"P{pid}"
        (lw, lh), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        label_y = max(y - 6, lh + baseline)
        cv2.rectangle(img, (x, label_y - lh - baseline), (x + lw + 4, label_y + baseline), color, -1)
        r, g, b = color[2], color[1], color[0]
        txt_color = (0, 0, 0) if (0.299*r + 0.587*g + 0.114*b) > 140 else (255, 255, 255)
        cv2.putText(img, label, (x + 2, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, txt_color, 1, cv2.LINE_AA)
        if deteccion['landmarks'] is not None:
            for (lx, ly) in deteccion['landmarks']:
                cv2.circle(img, (int(lx), int(ly)), 1, color, -1)

    # 2. Cabecera superior semitransparente
    cab = img.copy()
    cv2.rectangle(cab, (0, 0), (w_img, 36), (15, 15, 15), -1)
    cv2.addWeighted(cab, 0.65, img, 0.35, 0, img)
    cv2.putText(img, f"Rostros: {n}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    if modelo_usado:
        (tw, _), _ = cv2.getTextSize(f"Modelo: {modelo_usado}", cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, f"Modelo: {modelo_usado}", (w_img - tw - 8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 220), 1, cv2.LINE_AA)

    return img


def construir_html_resultados(detecciones, predicciones):
    """
    Construye un panel HTML independiente con los resultados por persona,
    usando el color BGR asignado por el detector a cada una.
    """
    if not detecciones:
        return "<div style='padding:12px;color:#888;font-family:sans-serif;'>Sin rostros detectados</div>"

    filas = []
    for det, pred in zip(detecciones, predicciones):
        pid       = det['person_id']
        color_bgr = det['color']            # OpenCV usa BGR
        r, g, b   = color_bgr[2], color_bgr[1], color_bgr[0]
        hex_color = f"#{r:02x}{g:02x}{b:02x}"
        emo       = pred.get('emocion', '?')
        conf      = pred.get('confianza', 0.0)
        pct       = conf * 100
        lum       = 0.299*r + 0.587*g + 0.114*b
        txt_color = "#000" if lum > 140 else "#fff"

        bar_html = (
            f"<div style='background:#333;border-radius:4px;height:10px;"
            f"flex:1;margin:0 8px;overflow:hidden;'>"
            f"<div style='background:{hex_color};width:{pct:.0f}%;height:100%;"
            f"border-radius:4px;'></div></div>"
        )
        fila = (
            f"<div style='display:flex;align-items:center;padding:7px 10px;"
            f"border-bottom:1px solid #2a2a2a;'>"
            f"  <span style='background:{hex_color};color:{txt_color};font-weight:700;"
            f"    border-radius:4px;padding:2px 8px;min-width:32px;text-align:center;"
            f"    font-size:13px;margin-right:10px;flex-shrink:0;'>P{pid}</span>"
            f"  <span style='color:#eee;min-width:85px;font-size:14px;'>{emo}</span>"
            f"  {bar_html}"
            f"  <span style='color:#aaa;font-size:13px;min-width:46px;"
            f"    text-align:right;'>{pct:.1f}%</span>"
            f"</div>"
        )
        filas.append(fila)

    return (
        "<div style='background:#1a1a1a;border-radius:8px;font-family:sans-serif;"
        "border:1px solid #333;overflow:hidden;'>"
        + "".join(filas)
        + "</div>"
    )

def comprimir_frame(frame, calidad=35):
    """Sin compresión — calidad completa para uso local/Docker"""
    return frame

def procesar_frame(frame, detector, predictor):
    """
    Pipeline principal.
    La detección se realiza sobre una copia reducida (más rápida),
    pero las anotaciones se dibujan sobre la imagen en resolución original.
    """
    if frame is None:
        return None
    try:
        h_orig, w_orig = frame.shape[:2]

        # Reducir solo para detección (acelera Haar + landmarks)
        MAX_DET = 640
        if w_orig > MAX_DET:
            escala_det = MAX_DET / w_orig
            frame_det = cv2.resize(frame, (MAX_DET, int(h_orig * escala_det)))
        else:
            escala_det = 1.0
            frame_det = frame

        detecciones_det = detector.detectar_rostros_landmarks(frame_det)

        if not detecciones_det:
            resultado = frame.copy()
            cv2.putText(resultado, "No se detectaron rostros", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(resultado, f"Modelo: {predictor.modelo_seleccionado}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            sin_det_html = "<div style='padding:12px;color:#888;font-family:sans-serif;'>Sin rostros detectados</div>"
            return comprimir_frame(resultado), sin_det_html

        # Escalar coordenadas de vuelta a resolución original
        inv = 1.0 / escala_det
        detecciones = []
        for det in detecciones_det:
            x, y, w, h = det['bbox']
            scaled_bbox = (int(x*inv), int(y*inv), int(w*inv), int(h*inv))
            scaled_lm = None
            if det['landmarks'] is not None:
                scaled_lm = det['landmarks'] * inv
            detecciones.append({
                'bbox':      scaled_bbox,
                'landmarks': scaled_lm,
                'color':     det['color'],
                'person_id': det['person_id']
            })

        predicciones = []
        modelo_usado = ""

        for det in detecciones:
            x, y, w, h = det['bbox']
            margen = 10
            x1 = max(0, x - margen)
            y1 = max(0, y - margen)
            x2 = min(frame.shape[1], x + w + margen)
            y2 = min(frame.shape[0], y + h + margen)
            # Recorte para el modelo: escalar a 480 px para mantener velocidad
            rostro_orig = frame[y1:y2, x1:x2]
            if rostro_orig.size == 0:
                predicciones.append({'emocion': 'Error', 'confianza': 0.0, 'modelo_usado': ''})
                continue
            rh, rw = rostro_orig.shape[:2]
            if rw > 96:
                rostro_small = cv2.resize(rostro_orig, (96, int(rh * 96 / rw)))
            else:
                rostro_small = rostro_orig
            prediccion = predictor.predecir_emocion(rostro_small)
            predicciones.append(prediccion)
            if 'modelo_usado' in prediccion:
                modelo_usado = prediccion['modelo_usado']

        frame_anotado = dibujar_resultados(frame, detecciones, predicciones, modelo_usado)
        html_panel = construir_html_resultados(detecciones, predicciones)
        return comprimir_frame(frame_anotado), html_panel

    except Exception as e:
        resultado = frame.copy()
        cv2.putText(resultado, f"Error", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        error_html = f"<div style='padding:12px;color:#f66;font-family:sans-serif;'>Error: {str(e)}</div>"
        return comprimir_frame(resultado), error_html

def crear_interfaz(detector, predictor):
    """Crea la interfaz Gradio para detección en tiempo real"""

    # Lock: si el modelo está ocupado, descarta el frame nuevo en lugar de acumularlo
    _lock = threading.Lock()
    _ultimo_resultado = [None, ""]   # [frame_anotado, html_panel]

    def procesar_video(frame, modelo_seleccionado):
        if frame is None:
            return _ultimo_resultado[0], _ultimo_resultado[1]
        if modelo_seleccionado != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_seleccionado)
        if not _lock.acquire(blocking=False):
            return _ultimo_resultado[0], _ultimo_resultado[1]  # ocupado → devolver último
        try:
            resultado = procesar_frame(frame, detector, predictor)
            if resultado is not None:
                frame_anotado, html_panel = resultado
                _ultimo_resultado[0] = frame_anotado
                _ultimo_resultado[1] = html_panel
            return _ultimo_resultado[0], _ultimo_resultado[1]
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

        results_panel = gr.HTML(label="Resultados por Persona")

        # Selector de modelo debajo de las cámaras
        modelo_dropdown = gr.Dropdown(
            choices=["CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
            value="CNN-10",
            label="Seleccionar Modelo de IA"
        )

        input_video.stream(
            fn=procesar_video,
            inputs=[input_video, modelo_dropdown],
            outputs=[output_video, results_panel],
            time_limit=60,
            stream_every=0.3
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