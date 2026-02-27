#!/bin/bash
# ─── Menú de inicio ───────────────────────────────────────────────────────────

echo ""
echo "╔══════════════════════════════════════════════════════╗"
echo "║     Sistema de Detección de Emociones — Tesis        ║"
echo "╠══════════════════════════════════════════════════════╣"
echo "║  [1]  Tiempo Real (webcam + selector de modelos)     ║"
echo "║  [2]  Multi Modo  (webcam + imagen + video)          ║"
echo "╚══════════════════════════════════════════════════════╝"
echo ""

# Si se pasó un argumento al contenedor, usarlo directamente
# Ejemplo: docker compose run app 1
if [ -n "$1" ]; then
    OPCION=$1
else
    read -p "  Selecciona una opción [1/2]: " OPCION
fi

case $OPCION in
    1)
        echo ""
        echo "▶  Iniciando detección en Tiempo Real..."
        echo "   Accede en: http://localhost:7860"
        echo ""
        exec python deteccion_emociones_tiempo_real.py
        ;;
    2)
        echo ""
        echo "▶  Iniciando Multi Modo..."
        echo "   Accede en: http://localhost:7860"
        echo ""
        exec python deteccion_emociones_multimodo.py
        ;;
    *)
        echo "❌ Opción inválida. Usa 1 o 2."
        exit 1
        ;;
esac
