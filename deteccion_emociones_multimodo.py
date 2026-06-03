#!/usr/bin/env python3
"""
Sistema de Detección de Emociones - Multi Modo
Convertido desde notebook Jupyter a script Python
Incluye detección en webcam, imagen y procesamiento de video
Emociones: Ira, Desprecio, Disgusto, Miedo, Felicidad, Tristeza, Sorpresa
"""
import csv
import subprocess
import sys
import threading
import torch
import cv2
import gradio as gr
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from pathlib import Path
import urllib.request
import os

def instalar_dependencias():
    """Instalar dependencias necesarias"""
    packages = [
        "torch", "torchvision", "torchaudio",
        "opencv-contrib-python>=4.8.0",
        "gradio",
        "numpy>=1.24.0",
        "Pillow"
    ]
    print("Instalando dependencias...")
    for pkg in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
            print(f"✓ {pkg.split('>=')[0]}")
        except:
            print(f"✗ Error instalando {pkg}")
    print("✓ Dependencias instaladas\n")

def verificar_sistema():
    """Verificar configuración del sistema"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Dispositivo: {device}")
    if torch.cuda.is_available():
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("   ⚠ Usando CPU (puede ser lento)")
    return device

def descargar_modelos_opencv():
    """Descargar modelos OpenCV necesarios"""
    models_dir = Path("opencv_models")
    models_dir.mkdir(exist_ok=True)
    models_urls = {
        "haarcascade_frontalface_default.xml": "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml",
        "lbfmodel.yaml": "https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml"
    }
    print("Descargando modelos OpenCV...")
    for filename, url in models_urls.items():
        filepath = models_dir / filename
        if not filepath.exists():
            try:
                urllib.request.urlretrieve(url, filepath)
                print(f"✓ {filename}")
            except Exception as e:
                print(f"✗ Error: {filename}")
        else:
            print(f"✓ {filename} ya existe")
    print("✓ Modelos OpenCV listos\n")

# =============================================================================
# ARQUITECTURAS DE MODELOS
# =============================================================================
class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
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

class CNN10(nn.Module):
    """CNN de 10 capas"""
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super(CNN10, self).__init__()
        self.name = "CNN-10"
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_rate/3),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_rate/3),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_rate/3),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(dropout_rate/3),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(256, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate), nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        return self.classifier(self.features(x))

class CBAM4CNN(nn.Module):
    """CNN con módulos CBAM"""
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
            nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(256, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate), nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.pool1(self.drop1(self.cbam1(F.relu(self.bn1(self.conv1(x))))))
        x = self.pool2(self.drop2(self.cbam2(F.relu(self.bn2(self.conv2(x))))))
        x = self.pool3(self.drop3(self.cbam3(F.relu(self.bn3(self.conv3(x))))))
        x = self.pool4(self.cbam4(F.relu(self.bn4(self.conv4(x)))))
        return self.classifier(x)

class ResNet50CBAM3D(nn.Module):
    """ResNet50 con CBAM y CNN 3D"""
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
            nn.BatchNorm3d(128), nn.ReLU(inplace=True),
            nn.Conv3d(128, 256, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(256, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate), nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.backbone(x)
        x = self.cbam(x)
        x = self.conv_reduce(x)
        x = x.unsqueeze(2)
        x = self.conv3d_blocks(x)
        return self.classifier(x)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))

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
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)
        )
        self.ca = ChannelAttention(out_channels)
        self.sa = SpatialAttention()
    def forward(self, x):
        x = self.conv(x)
        x = x * self.ca(x)
        return x * self.sa(x)

class SCAN(nn.Module):
    """Spatial-Channel Attention Network"""
    def __init__(self, num_classes=7, dropout_rate=0.3):
        super().__init__()
        self.name = "SCAN"
        self.features = nn.Sequential(
            SCANBlock(1, 64), nn.MaxPool2d(2),
            SCANBlock(64, 128), nn.MaxPool2d(2),
            SCANBlock(128, 256), nn.MaxPool2d(2),
            SCANBlock(256, 512), nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(512, 256),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate), nn.Linear(256, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# =============================================================================
# SISTEMA DE CARGA DE MODELOS
# =============================================================================
def cargar_modelos(models_dir, device):
    """Carga todos los modelos entrenados"""
    modelos = {}
    inference_models_dir = Path("models_inference")
    
    arquitecturas = {
        "CNN-10": CNN10(num_classes=7),
        "CBAM-4CNN": CBAM4CNN(num_classes=7),
        "ResNet50-CBAM-3DCNN": ResNet50CBAM3D(num_classes=7),
        "SCAN": SCAN(num_classes=7)
    }
    
    print("Cargando modelos...")
    for nombre, modelo in arquitecturas.items():
        model_files = list(models_dir.glob(f"{nombre}_complete_*.pth"))
        if not model_files:
            model_files = list(inference_models_dir.glob(f"*{nombre}*.pth"))
        if not model_files:
            inference_patterns = ["CK+", "AffectNet", "FER2013", "FER2013Plus", "FERPlus", "Emotic"]
            for pattern in inference_patterns:
                potential_files = list(inference_models_dir.glob(f"{pattern}_emotion_model_inference.pth"))
                if potential_files:
                    model_files = potential_files
                    break
        if not model_files:
            print(f"  ⚠ {nombre}: No encontrado")
            continue
        try:
            checkpoint = torch.load(model_files[0], map_location=device, weights_only=False)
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
            modelos[nombre] = modelo
            print(f"  ✓ {nombre}")
        except Exception as e:
            print(f"  ✗ {nombre}: {str(e)}")
            try:
                modelo_generico = CNN10(num_classes=7)
                modelo_generico.load_state_dict(torch.load(model_files[0], map_location=device, weights_only=False))
                modelo_generico.to(device)
                modelo_generico.eval()
                modelos[nombre] = modelo_generico
                print(f"  ✓ {nombre}: Cargado como modelo genérico")
            except:
                print(f"  ✗ {nombre}: Error en carga genérica")
    
    if not modelos:
        raise ValueError(f"No se cargó ningún modelo desde {models_dir} o models_inference")
    print(f"\n✓ {len(modelos)} modelos cargados\n")
    return modelos

# =============================================================================
# DETECTOR DE ROSTROS
# =============================================================================
class DetectorRostros:
    """Detector de rostros con landmarks"""
    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier("opencv_models/haarcascade_frontalface_default.xml")
        self.facemark = cv2.face.createFacemarkLBF()
        self.facemark.loadModel("opencv_models/lbfmodel.yaml")
        self.person_colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
            (0, 255, 255), (128, 0, 128), (255, 165, 0), (0, 128, 255), (128, 128, 0)
        ]
        print("✓ Detector de rostros inicializado")
    
    def detectar_rostros_landmarks(self, imagen):
        """Detecta rostros y landmarks"""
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
            resultados.append({
                'bbox': (x, y, w, h),
                'landmarks': landmarks[idx][0] if ok and idx < len(landmarks) else None,
                'color': self.person_colors[idx % len(self.person_colors)],
                'person_id': idx + 1
            })
        return resultados

# =============================================================================
# PREDICTOR DE EMOCIONES
# =============================================================================
class PredictorEmociones:
    """Predictor que usa múltiples modelos"""
    def __init__(self, modelos, transform, class_names, device):
        self.modelos = modelos
        self.transform = transform
        self.class_names = class_names
        self.device = device
        self.modelo_seleccionado = "CNN-10"  # igual que Código 1
        print(f"✓ Predictor inicializado con {len(modelos)} modelos")
        print(f"  Modelos disponibles: {list(modelos.keys())}")
    
    def cambiar_modelo(self, nombre_modelo):
        if nombre_modelo in self.modelos:
            self.modelo_seleccionado = nombre_modelo
            print(f"Modelo cambiado a: {nombre_modelo}")
        else:
            print(f"⚠ Modelo '{nombre_modelo}' no disponible")
    
    def predecir_emocion(self, rostro_crop):
        try:
            rostro_tensor = self.transform(rostro_crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                return self._predecir_modelo_individual(rostro_tensor, self.modelo_seleccionado)
        except Exception as e:
            print(f"Error en predicción: {e}")
            return {'emocion': 'Error', 'confianza': 0.0, 'distribucion': {}, 'modelo_usado': self.modelo_seleccionado}
    
    def _predecir_modelo_individual(self, rostro_tensor, nombre_modelo):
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

# =============================================================================
# FUNCIONES DE PROCESAMIENTO
# =============================================================================
def dibujar_resultados(imagen, detecciones, predicciones, modelo_usado=""):
    """
    Dibuja rectángulos, etiquetas P1/P2..., emoción con confianza y landmarks
    sobre cada rostro. Cabecera superior semitransparente con conteo y modelo activo.
    """
    img = imagen.copy()
    h_img, w_img = img.shape[:2]
    n = len(detecciones)

    # Escala dinámica de fuente según resolución (mínimo 0.45, máximo 0.85)
    escala_fuente = max(0.45, min(0.85, w_img / 1280))
    grosor_linea  = max(1, int(w_img / 640))

    # 1. Rectángulos, etiquetas, emoción y landmarks
    for det, pred in zip(detecciones, predicciones):
        x, y, w, h = det['bbox']
        color = det['color']
        pid   = det['person_id']

        # Rectángulo del rostro (grosor dinámico)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, grosor_linea + 1)

        # ── Etiqueta superior: "P1 | Felicidad 94%" ──────────────────────
        emocion   = pred.get('emocion', '?')
        confianza = pred.get('confianza', 0.0)
        label_top = f"P{pid} | {emocion} {confianza*100:.0f}%"

        (lw, lh), baseline = cv2.getTextSize(
            label_top, cv2.FONT_HERSHEY_SIMPLEX, escala_fuente, grosor_linea)
        label_y = max(y - 6, lh + baseline + 4)

        # Fondo sólido del color de la persona
        cv2.rectangle(img,
                      (x, label_y - lh - baseline - 2),
                      (x + lw + 6, label_y + baseline + 2),
                      color, -1)

        # Texto blanco o negro según luminosidad del color
        r, g, b = color[2], color[1], color[0]
        txt_color = (0, 0, 0) if (0.299*r + 0.587*g + 0.114*b) > 140 else (255, 255, 255)
        cv2.putText(img, label_top, (x + 3, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, escala_fuente,
                    txt_color, grosor_linea, cv2.LINE_AA)

        # ── Barra de confianza debajo del rectángulo ───────────────────────
        barra_h    = max(5, int(h_img * 0.007))   # altura proporcional a la imagen
        barra_y    = y + h + 3
        barra_x2   = x + w
        barra_fill = x + int(w * confianza)

        # Fondo oscuro de la barra
        cv2.rectangle(img, (x, barra_y), (barra_x2, barra_y + barra_h),
                      (40, 40, 40), -1)
        # Relleno con el color de la persona
        if barra_fill > x:
            cv2.rectangle(img, (x, barra_y), (barra_fill, barra_y + barra_h),
                          color, -1)

        # ── Landmarks ─────────────────────────────────────────────────────
        if det['landmarks'] is not None:
            for (lx, ly) in det['landmarks']:
                cv2.circle(img, (int(lx), int(ly)), max(1, grosor_linea - 1), color, -1)

    # 2. Cabecera superior semitransparente
    cab = img.copy()
    cv2.rectangle(cab, (0, 0), (w_img, 38), (15, 15, 15), -1)
    cv2.addWeighted(cab, 0.65, img, 0.35, 0, img)
    cv2.putText(img, f"Rostros: {n}", (8, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    if modelo_usado:
        txt_mod = f"Modelo: {modelo_usado}"
        (tw, _), _ = cv2.getTextSize(txt_mod, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, txt_mod, (w_img - tw - 8, 26),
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
    """Sin compresión — igual que Código 1"""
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

def _reencoder_ffmpeg(input_path, output_path, audio_source=None):
    """Re-encoda a H264 usando ffmpeg para reproduccion en navegador.
    Si se indica audio_source, mezcla el audio del video original con
    el video procesado (sin audio) de input_path."""
    try:
        if audio_source:
            # Dos entradas: video procesado + audio del original
            cmd = [
                "ffmpeg", "-y",
                "-i", input_path,       # video procesado (sin audio)
                "-i", audio_source,     # video original (fuente de audio)
                "-map", "0:v:0",        # tomar video del primer input
                "-map", "1:a?",         # tomar audio del segundo input (? = no falla si no hay audio)
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "fast",
                "-acodec", "aac", "-b:a", "192k",
                "-shortest",            # cortar al stream más corto
                "-movflags", "+faststart",
                output_path
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-i", input_path,
                "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "23", "-preset", "fast",
                "-movflags", "+faststart",
                output_path
            ]
        result = subprocess.run(cmd, capture_output=True, timeout=300)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def procesar_video_archivo(video_path, modelo_seleccionado, detector, predictor, progress=gr.Progress()):
    """
    Procesa el video frame a frame y genera un MP4 (H264 vía ffmpeg o mp4v como fallback)
    y un CSV con los resultados.
    Los archivos se guardan en un directorio temporal del sistema.
    Retorna (video_path, csv_path) o (None, None) si falla.
    """
    import tempfile
    if video_path is None:
        print("✗ No se proporcionó video")
        return None, None
    try:
        print(f"\nProcesando video: {video_path}")
        print(f"Usando modelo: {modelo_seleccionado}")

        if modelo_seleccionado != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_seleccionado)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("✗ No se pudo abrir el video")
            return None, None

        fps          = cap.get(cv2.CAP_PROP_FPS) or 25
        fps          = max(1, fps)
        src_w        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h        = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"   {src_w}x{src_h} @ {fps:.1f}fps, {total_frames} frames")

        tmp_dir    = tempfile.mkdtemp(prefix="emociones_")
        raw_path   = os.path.join(tmp_dir, "raw.avi")
        final_path = os.path.join(tmp_dir, "video_procesado.mp4")
        csv_path   = os.path.join(tmp_dir, "resultados_emociones.csv")

        # ── Primer frame para conocer el tamaño real de salida ────────────
        ret, primer_frame = cap.read()
        if not ret:
            cap.release()
            return None, None

        resultado_prueba = procesar_frame(primer_frame, detector, predictor)
        if resultado_prueba is None:
            cap.release()
            return None, None
        frame_prueba, _ = resultado_prueba
        out_h, out_w = frame_prueba.shape[:2]
        print(f"   Tamaño de salida: {out_w}x{out_h}")

        # Escribir con XVID → luego re-encodar con ffmpeg a H264
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out    = cv2.VideoWriter(raw_path, fourcc, fps, (out_w, out_h))
        if not out.isOpened():
            # Fallback: intentar con mp4v directo
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out    = cv2.VideoWriter(final_path, fourcc, fps, (out_w, out_h))
            raw_path = final_path   # escribir directo al final
        if not out.isOpened():
            print("✗ No se pudo crear escritor de video")
            cap.release()
            return None, None

        csv_filas   = []
        frame_count = 0

        # Escribir el primer frame ya procesado
        out.write(frame_prueba)
        frame_count = 1

        # ── Bucle principal ───────────────────────────────────────────────
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            resultado = procesar_frame(frame, detector, predictor)
            if resultado is not None:
                frame_procesado, _ = resultado
                if frame_procesado is not None:
                    # Asegurar dimensiones consistentes
                    if frame_procesado.shape[1] != out_w or frame_procesado.shape[0] != out_h:
                        frame_procesado = cv2.resize(frame_procesado, (out_w, out_h))
                    out.write(frame_procesado)

            # ── Datos CSV ─────────────────────────────────────────────────
            try:
                h_f, w_f = frame.shape[:2]
                escala = 640 / w_f if w_f > 640 else 1.0
                frame_small = cv2.resize(frame, (int(w_f*escala), int(h_f*escala))) if escala < 1 else frame
                detecciones_csv = detector.detectar_rostros_landmarks(frame_small)
                inv = 1.0 / escala
                for det in detecciones_csv:
                    rx, ry, rw, rh = det['bbox']
                    x1 = max(0, int(rx*inv) - 10)
                    y1 = max(0, int(ry*inv) - 10)
                    x2 = min(frame.shape[1], int((rx+rw)*inv) + 10)
                    y2 = min(frame.shape[0], int((ry+rh)*inv) + 10)
                    rostro_crop = frame[y1:y2, x1:x2]
                    if rostro_crop.size > 0:
                        pred = predictor.predecir_emocion(rostro_crop)
                        csv_filas.append({
                            'fotograma':  frame_count,
                            'persona_id': det['person_id'],
                            'emocion':    pred['emocion'],
                            'confianza':  round(pred['confianza'], 4)
                        })
            except Exception:
                pass

            frame_count += 1
            if total_frames > 0 and frame_count % 10 == 0:
                progress(frame_count / total_frames, desc=f"Frame {frame_count}/{total_frames}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        # ── Guardar CSV ────────────────────────────────────────────────────
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['fotograma', 'persona_id', 'emocion', 'confianza'])
            writer.writeheader()
            writer.writerows(csv_filas)
        print(f"✓ CSV: {len(csv_filas)} filas")

        # ── Re-encodar a H264 y mezclar audio original ───────────────────
        progress(0.97, desc="Re-encodando a H264 + audio...")
        if raw_path != final_path:
            if _reencoder_ffmpeg(raw_path, final_path, audio_source=video_path):
                os.remove(raw_path)
                print("✓ Re-encode H264 + audio OK")
            else:
                # ffmpeg no disponible: convertir raw.avi → mp4 con mp4v via OpenCV
                print("⚠ ffmpeg no disponible — re-encodando con OpenCV mp4v...")
                cap2 = cv2.VideoCapture(raw_path)
                fourcc2 = cv2.VideoWriter_fourcc(*'mp4v')
                out2    = cv2.VideoWriter(final_path, fourcc2, fps, (out_w, out_h))
                while True:
                    ret2, fr2 = cap2.read()
                    if not ret2:
                        break
                    out2.write(fr2)
                cap2.release()
                out2.release()
                os.remove(raw_path)
                print("✓ Re-encode mp4v OK")

        if os.path.exists(final_path) and os.path.getsize(final_path) > 0:
            print(f"✓ {frame_count} frames procesados — {os.path.getsize(final_path)/1024/1024:.1f} MB")
            return final_path, csv_path
        else:
            print("✗ Archivo final vacío o inexistente")
            return None, None

    except Exception as e:
        import traceback
        print(f"✗ Error procesando video: {str(e)}")
        traceback.print_exc()
        return None, None

# =============================================================================
# INTERFAZ GRADIO
# =============================================================================
def crear_interfaz(detector, predictor):
    """Crea la interfaz multi-modo (detector y predictor inyectados)"""

    # ── Webcam: lock no-bloqueante igual que deteccion_emociones_tiempo_real ──
    # Si el modelo está ocupado procesando el frame anterior, se descarta el
    # frame nuevo y se devuelve el último resultado listo → sin cola, sin lag.
    _lock = threading.Lock()
    _ultimo_resultado = [None, ""]   # [frame_anotado, html_panel]

    def stream_fn(frame, modelo_sel):
        if frame is None:
            return _ultimo_resultado[0], _ultimo_resultado[1]

        if modelo_sel != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_sel)

        if not _lock.acquire(blocking=False):
            # Ocupado → devolver último resultado sin bloquear
            return _ultimo_resultado[0], _ultimo_resultado[1]

        try:
            resultado = procesar_frame(frame, detector, predictor)
            if resultado is not None:
                frame_anotado, html_panel = resultado
                _ultimo_resultado[0] = frame_anotado
                _ultimo_resultado[1] = html_panel
            return _ultimo_resultado[0], _ultimo_resultado[1]
        finally:
            _lock.release()

    def analizar_imagen(imagen, modelo_sel):
        if imagen is None:
            return None, ""

        if modelo_sel != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_sel)
        
        resultado = procesar_frame(imagen, detector, predictor)

        if resultado is None:
            return None, ""

        return resultado

    def procesar_video_fn(video_path, modelo_sel, progress=gr.Progress()):
        """Wrapper de video que pasa detector/predictor"""
        return procesar_video_archivo(video_path, modelo_sel, detector, predictor, progress)

    with gr.Blocks(title="Detección de Emociones Multi-Modo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # Sistema de Detección de Emociones Multi-Modo
        
        **Emociones detectadas:** Ira, Desprecio, Disgusto, Miedo, Felicidad, Tristeza, Sorpresa
        """)

        with gr.Tabs():
            # ── TAB WEBCAM ──────────────────────────────────────────────────
            with gr.Tab("Webcam"):
                gr.Markdown("### Detección en Tiempo Real - Multimodo")
                with gr.Row():
                    webcam_input = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        label="Cámara en vivo"
                    )
                    webcam_output = gr.Image(label="Detección de Emociones")

                webcam_panel = gr.HTML(label="Resultados por Persona")

                modelo_dropdown_webcam = gr.Dropdown(
                    choices=["CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="CNN-10",
                    label="Seleccionar Modelo de IA"
                )

                webcam_input.stream(
                    fn=stream_fn,
                    inputs=[webcam_input, modelo_dropdown_webcam],
                    outputs=[webcam_output, webcam_panel],
                    time_limit=60,
                    stream_every=0.3,
                )

            # ── TAB IMAGEN ──────────────────────────────────────────────────
            with gr.Tab("Imagen"):
                gr.Markdown("### Análisis de Imagen Estática")
                with gr.Row():
                    with gr.Column():
                        image_input = gr.Image(
                            sources=["upload", "webcam", "clipboard"],
                            type="numpy",
                            label="Cargar Imagen"
                        )
                        image_button = gr.Button("Analizar Imagen", variant="primary")
                    image_output = gr.Image(label="Resultado")

                image_panel = gr.HTML(label="Resultados por Persona")

                modelo_dropdown_imagen = gr.Dropdown(
                    choices=["CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="CNN-10",
                    label="Seleccionar Modelo de IA"
                )

                image_button.click(
                    fn=analizar_imagen,
                    inputs=[image_input, modelo_dropdown_imagen],
                    outputs=[image_output, image_panel]
                )

            # ── TAB VIDEO ───────────────────────────────────────────────────
            with gr.Tab("Video"):
                gr.Markdown("### Procesamiento de Video Completo")
                video_input = gr.Video(label="Cargar Video")
                modelo_dropdown_video = gr.Dropdown(
                    choices=["CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="CNN-10",
                    label="Seleccionar Modelo de IA"
                )
                video_button = gr.Button("▶ Procesar Video", variant="primary", size="lg")

                # Mensaje de estado — siempre visible
                status_html = gr.HTML(
                    value="""<div style="background:#1a1a2e;border:1px solid #3a3a6a;border-radius:10px;
                            padding:14px 20px;font-family:sans-serif;display:flex;
                            align-items:center;gap:12px;">
                      <span style="font-size:20px;">ℹ️</span>
                      <span style="color:#9090cc;font-size:14px;">
                        Carga un video y presiona <b>▶ Procesar Video</b> para comenzar.
                      </span>
                    </div>"""
                )

                # Archivos de descarga — siempre visibles, vacíos hasta que haya resultado
                with gr.Row():
                    file_dl_video = gr.File(
                        label="⬇  Descargar Video procesado (.mp4)",
                        visible=True,
                        interactive=False,
                        value=None,
                    )
                    file_dl_csv = gr.File(
                        label="⬇  Descargar CSV de resultados",
                        visible=True,
                        interactive=False,
                        value=None,
                    )

                def procesar_video_tab(video_path, modelo_sel, progress=gr.Progress()):
                    """Procesa el video y devuelve estado + rutas de archivo directamente."""
                    HTML_ESPERA = """<div style="background:#1a1a2e;border:1px solid #3a3a6a;border-radius:10px;
                            padding:14px 20px;font-family:sans-serif;display:flex;
                            align-items:center;gap:12px;">
                      <span style="font-size:20px;">ℹ️</span>
                      <span style="color:#9090cc;font-size:14px;">
                        Carga un video y presiona <b>▶ Procesar Video</b> para comenzar.
                      </span>
                    </div>"""

                    if video_path is None:
                        return (
                            HTML_ESPERA,
                            None,
                            None,
                        )

                    vpath, cpath = procesar_video_fn(video_path, modelo_sel, progress)
                    ok = vpath is not None

                    n_frames = 0
                    if ok:
                        try:
                            cap_tmp = cv2.VideoCapture(vpath)
                            n_frames = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT))
                            cap_tmp.release()
                        except Exception:
                            pass

                    if ok:
                        html_estado = f"""<div style="background:#0d2010;border:1px solid #3aaa5a;
                                border-radius:10px;padding:14px 20px;font-family:sans-serif;
                                display:flex;align-items:center;gap:12px;">
                          <span style="font-size:20px;">✅</span>
                          <span style="color:#7eeaa0;font-size:14px;font-weight:600;">
                            Video procesado correctamente — {n_frames} frames analizados.
                            Descarga los archivos abajo.
                          </span>
                        </div>"""
                        return (html_estado, vpath, cpath)
                    else:
                        html_estado = """<div style="background:#200d0d;border:1px solid #aa3a3a;
                                border-radius:10px;padding:14px 20px;font-family:sans-serif;
                                display:flex;align-items:center;gap:12px;">
                          <span style="font-size:20px;">❌</span>
                          <span style="color:#ee8080;font-size:14px;font-weight:600;">
                            Error al procesar el video. Revisa la consola para más detalles.
                          </span>
                        </div>"""
                        return (html_estado, None, None)

                video_button.click(
                    fn=procesar_video_tab,
                    inputs=[video_input, modelo_dropdown_video],
                    outputs=[status_html, file_dl_video, file_dl_csv],
                    show_progress=True,
                )

        gr.Markdown("""
        ---
        **Modelos:** CNN-10, CBAM-4CNN, ResNet50-CBAM-3DCNN, SCAN  
        **Precisión:** Combinación inteligente de 4 arquitecturas diferentes
        """)

    return demo

# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================
def main():
    """Función principal"""
    print("Sistema de Detección de Emociones Multi-Modo")
    print("=" * 50)

    # 1. Verificar sistema
    global device
    device = verificar_sistema()

    # 2. Descargar modelos OpenCV
    descargar_modelos_opencv()

    # 3. Configurar transformaciones
    global transform, class_names
    class_names = ["Ira", "Desprecio", "Disgusto", "Miedo", "Felicidad", "Tristeza", "Sorpresa"]
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 4. Cargar modelos entrenados
    MODELS_DIR = Path("redes_entrenadas")
    try:
        modelos_cargados = cargar_modelos(MODELS_DIR, device)
    except Exception as e:
        print(f"✗ Error fatal: {e}")
        print("⚠ Asegúrate de que los modelos estén en: redes_entrenadas/")
        sys.exit(1)

    # 5. Inicializar componentes
    global detector, predictor
    detector = DetectorRostros()
    predictor = PredictorEmociones(modelos_cargados, transform, class_names, device)

    # 6. Crear interfaz (inyectando detector y predictor)
    print("Iniciando aplicación Gradio...")
    demo = crear_interfaz(detector, predictor)

    # 7. Lanzar aplicación
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        root_path="",
        debug=True,
        show_error=True,
    )

    print("""
╔═════════════════════════════════════════════╗
║  APLICACIÓN INICIADA CORRECTAMENTE          ║
╠═════════════════════════════════════════════╣
║  URL: http://localhost:7860                 ║
║                                             ║
║  Webcam - Tiempo real                    ║
║  Imagen - Análisis rápido               ║
║  Video - Procesamiento completo          ║
╚═════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    main()