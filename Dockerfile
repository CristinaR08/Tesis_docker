# ─── Base: CUDA 12.1 + cuDNN 8 sobre Ubuntu 22.04 ────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Evitar prompts interactivos durante la instalación
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Variables para que Gradio y HuggingFace no intenten conectarse a internet
ENV GRADIO_ANALYTICS_ENABLED=false
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1

# ─── Dependencias del sistema ─────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    python3.11-distutils \
    # OpenCV necesita estas librerías
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    libgl1-mesa-glx \
    libgtk-3-0 \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    # Utilidades
    wget \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Establecer python3.11 como default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Actualizar pip
RUN python -m pip install --upgrade pip

# ─── Directorio de trabajo ────────────────────────────────────────────────────
WORKDIR /app

# ─── Instalar dependencias Python ────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ─── Copiar scripts de la aplicación ─────────────────────────────────────────
COPY deteccion_emociones_tiempo_real.py .
COPY deteccion_emociones_multimodo.py .
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

# ─── Crear carpetas necesarias ────────────────────────────────────────────────
RUN mkdir -p opencv_models redes_entrenadas videos_procesados

# ─── Puerto de Gradio ─────────────────────────────────────────────────────────
EXPOSE 7860

# ─── Punto de entrada ────────────────────────────────────────────────────────
ENTRYPOINT ["/app/entrypoint.sh"]