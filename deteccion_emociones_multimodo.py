#!/usr/bin/env python3
"""
Sistema de Detección de Emociones - Multi Modo
Convertido desde notebook Jupyter a script Python
Incluye detección en webcam, imagen y procesamiento de video
Emociones: Ira, Desprecio, Disgusto, Miedo, Felicidad, Tristeza, Sorpresa
"""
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
        self.modelo_seleccionado = "Ensemble (Todos)"  # igual que Código 1
        print(f"✓ Predictor inicializado con {len(modelos)} modelos")
        print(f"  Modelos disponibles: {list(modelos.keys())}")
    
    def cambiar_modelo(self, nombre_modelo):
        if nombre_modelo == "Ensemble (Todos)" or nombre_modelo in self.modelos:
            self.modelo_seleccionado = nombre_modelo
            print(f"Modelo cambiado a: {nombre_modelo}")
        else:
            print(f"⚠ Modelo '{nombre_modelo}' no disponible")
    
    def predecir_emocion(self, rostro_crop):
        try:
            rostro_tensor = self.transform(rostro_crop).unsqueeze(0).to(self.device)
            with torch.no_grad():
                if self.modelo_seleccionado == "Ensemble (Todos)":
                    return self._predecir_ensemble(rostro_tensor)
                else:
                    return self._predecir_modelo_individual(rostro_tensor, self.modelo_seleccionado)
        except Exception as e:
            print(f"Error en predicción: {e}")
            return {'emocion': 'Error', 'confianza': 0.0, 'distribucion': {}, 'modelo_usado': self.modelo_seleccionado}
    
    def _predecir_ensemble(self, rostro_tensor):
        probabilidades_acumuladas = torch.zeros(len(self.class_names)).to(self.device)
        for modelo in self.modelos.values():
            salida = modelo(rostro_tensor)
            probs = F.softmax(salida, dim=1)[0]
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
            'modelo_usado': 'Ensemble (Todos)'
        }
    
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
    """Dibuja resultados en la imagen (idéntico al Código 1)"""
    img = imagen.copy()
    for det, pred in zip(detecciones, predicciones):
        x, y, w, h = det['bbox']
        color = det['color']
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
        if det['landmarks'] is not None:
            for (lx, ly) in det['landmarks']:
                cv2.circle(img, (int(lx), int(ly)), 1, color, -1)
        cv2.putText(img, f"Persona {det['person_id']}", (x, y - 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.putText(img, f"{pred['emocion']} ({pred['confianza']*100:.1f}%)", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(img, f"Rostros: {len(detecciones)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if modelo_usado:
        cv2.putText(img, f"Modelo: {modelo_usado}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img

def comprimir_frame(frame, calidad=35):
    """Sin compresión — igual que Código 1"""
    return frame

def procesar_frame(frame, detector, predictor):
    """
    Pipeline principal (idéntico al Código 1).
    Recibe el frame + instancias de detector y predictor.
    """
    if frame is None:
        return None
    try:
        h, w = frame.shape[:2]
        if w > 480:
            escala = 480 / w
            frame = cv2.resize(frame, (480, int(h * escala)))

        detecciones = detector.detectar_rostros_landmarks(frame)

        if not detecciones:
            resultado = frame.copy()
            cv2.putText(resultado, "No se detectaron rostros", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(resultado, f"Modelo: {predictor.modelo_seleccionado}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            return comprimir_frame(resultado)

        predicciones = []
        modelo_usado = ""

        for det in detecciones:
            x, y, w, h = det['bbox']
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

def procesar_video_archivo(video_path, modelo_seleccionado, detector, predictor, progress=gr.Progress()):
    """
    Procesa un archivo de video completo.
    Recibe detector y predictor explícitamente.
    """
    if video_path is None:
        print("✗ No se proporcionó video")
        return None
    try:
        print(f"\nProcesando video: {video_path}")
        print(f"Usando modelo: {modelo_seleccionado}")

        # Cambiar modelo si es necesario
        if modelo_seleccionado != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_seleccionado)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("✗ No se pudo abrir el video")
            return None

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"   {width}x{height} @ {fps}fps, {total_frames} frames")

        output_dir = Path("videos_procesados")
        output_dir.mkdir(exist_ok=True)
        timestamp = int(os.path.getmtime(video_path))
        output_path = str(output_dir / f"video_procesado_{timestamp}.mp4")

        codecs = ['mp4v', 'avc1', 'H264', 'X264', 'MJPG']
        out = None
        for codec in codecs:
            try:
                fourcc = cv2.VideoWriter_fourcc(*codec)
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                if out.isOpened():
                    print(f"   ✓ Usando codec: {codec}")
                    break
                else:
                    out.release()
            except:
                continue

        if out is None or not out.isOpened():
            print("✗ No se pudo crear escritor de video")
            cap.release()
            return None

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_procesado = procesar_frame(frame, detector, predictor)
            if frame_procesado is not None:
                # procesar_frame puede devolver un frame redimensionado; reescalar al tamaño original
                frame_salida = cv2.resize(frame_procesado, (width, height))
                out.write(frame_salida)
            frame_count += 1
            if total_frames > 0 and frame_count % 10 == 0:
                progress(frame_count / total_frames, desc=f"Frame {frame_count}/{total_frames}")

        cap.release()
        out.release()
        cv2.destroyAllWindows()

        if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
            print(f"✓ Video procesado: {output_path}")
            print(f"   {frame_count} frames, {os.path.getsize(output_path)/1024/1024:.2f} MB")
            return output_path
        else:
            return None

    except Exception as e:
        print(f"✗ Error procesando video: {str(e)}")
        return None

# =============================================================================
# INTERFAZ GRADIO
# =============================================================================
def crear_interfaz(detector, predictor):
    """Crea la interfaz multi-modo (detector y predictor inyectados)"""

    # ── Webcam: worker thread dedicado ─────────────────────────────────────
    # Con múltiples tabs Gradio reparte sus threads y el lock del Código 1
    # nunca se libera a tiempo → imagen congelada. El worker corre independiente
    # del thread pool de Gradio, igual que el Código 1 pero sin esa limitación.
    _frame_slot    = [None]   # último frame recibido (se sobreescribe si llega uno nuevo)
    _result_slot   = [None]   # último resultado listo
    _modelo_slot   = ["Ensemble (Todos)"]
    _frame_event   = threading.Event()   # señala que hay frame nuevo para procesar

    def _worker():
        while True:
            # Esperar hasta que llegue un frame nuevo (sin quemar CPU)
            _frame_event.wait()
            _frame_event.clear()

            # Tomar el frame más reciente
            frame = _frame_slot[0]
            if frame is None:
                continue

            # Cambiar modelo si el usuario lo eligió
            modelo = _modelo_slot[0]
            if modelo != predictor.modelo_seleccionado:
                predictor.cambiar_modelo(modelo)

            resultado = procesar_frame(frame, detector, predictor)
            _result_slot[0] = resultado

    _worker_thread = threading.Thread(target=_worker, daemon=True)
    _worker_thread.start()

    def stream_fn(frame, modelo_sel):
        # Registrar modelo y depositar frame (Gradio retorna en microsegundos)
        if frame is not None:
            _modelo_slot[0] = modelo_sel
            _frame_slot[0] = frame
            _frame_event.set()   # despertar al worker

        # Devolver último resultado listo; si aún no hay ninguno, devolver
        # el frame crudo para que la imagen de salida no quede congelada/negra
        resultado = _result_slot[0]
        if resultado is not None:
            return resultado
        return frame   # fallback: mostrar frame sin anotar hasta el primer resultado

    def analizar_imagen(imagen, modelo_sel):
        """Análisis de imagen estática"""
        if imagen is None:
            return None
        if modelo_sel != predictor.modelo_seleccionado:
            predictor.cambiar_modelo(modelo_sel)
        return procesar_frame(imagen, detector, predictor)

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
            with gr.Tab("📹 Webcam"):
                gr.Markdown("### Detección en Tiempo Real - Multimodo")
                with gr.Row():
                    webcam_input = gr.Image(
                        sources=["webcam"],
                        streaming=True,
                        label="Cámara en vivo"
                    )
                    webcam_output = gr.Image(label="Detección de Emociones")

                modelo_dropdown_webcam = gr.Dropdown(
                    choices=["Ensemble (Todos)", "CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="Ensemble (Todos)",
                    label="Seleccionar Modelo de IA"
                )

                webcam_input.stream(
                    fn=stream_fn,
                    inputs=[webcam_input, modelo_dropdown_webcam],
                    outputs=[webcam_output],
                    time_limit=60,
                    stream_every=0.3,
                )

            # ── TAB IMAGEN ──────────────────────────────────────────────────
            with gr.Tab("🖼️ Imagen"):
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

                modelo_dropdown_imagen = gr.Dropdown(
                    choices=["Ensemble (Todos)", "CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="Ensemble (Todos)",
                    label="Seleccionar Modelo de IA"
                )

                image_button.click(
                    fn=analizar_imagen,
                    inputs=[image_input, modelo_dropdown_imagen],
                    outputs=[image_output]
                )

            # ── TAB VIDEO ───────────────────────────────────────────────────
            with gr.Tab("🎬 Video"):
                gr.Markdown("### Procesamiento de Video Completo")
                with gr.Row():
                    with gr.Column():
                        video_input = gr.Video(label="Cargar Video")
                        video_button = gr.Button("▶ Procesar Video", variant="primary", size="lg")
                    with gr.Column():
                        video_output = gr.Video(label="Video Procesado", autoplay=False)
                        gr.Markdown("**Videos guardados en:** `videos_procesados/`")

                modelo_dropdown_video = gr.Dropdown(
                    choices=["Ensemble (Todos)", "CNN-10", "CBAM-4CNN", "ResNet50-CBAM-3DCNN", "SCAN"],
                    value="Ensemble (Todos)",
                    label="Seleccionar Modelo de IA"
                )

                video_button.click(
                    fn=procesar_video_fn,
                    inputs=[video_input, modelo_dropdown_video],
                    outputs=[video_output],
                    show_progress=True
                )

        gr.Markdown("""
        ---
        **Modelos:** CNN-10, CBAM-4CNN, ResNet50-CBAM-3DCNN, SCAN (Ensemble)  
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
        max_threads=2,   # limita hilos del servidor → evita que Gradio encole frames en webcam
    )

    print("""
╔═════════════════════════════════════════════╗
║  APLICACIÓN INICIADA CORRECTAMENTE          ║
╠═════════════════════════════════════════════╣
║  URL: http://localhost:7860                 ║
║                                             ║
║  📹 Webcam - Tiempo real                    ║
║  🖼️  Imagen - Análisis rápido               ║
║  🎬 Video - Procesamiento completo          ║
╚═════════════════════════════════════════════╝
""")

if __name__ == "__main__":
    main()
