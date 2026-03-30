# Docker — Detección de Emociones

## Uso

### Primera vez — construir la imagen (tarda ~10-15 min)

cd tu_proyecto

docker compose build

### Ejecutar con menú interactivo

docker compose run --rm -p 7860:7860 emociones

Aparecerá el menú:
```
[1]  Tiempo Real
[2]  Multi Modo
Selecciona una opción [1/2]:
```

### Ejecutar directamente sin menú

# Tiempo Real:
docker compose run --rm -p 7860:7860 emociones 1

# Multi Modo:
docker compose run --rm -p 7860:7860 emociones 2


### Acceder a la interfaz
Abre en el navegador: **http://localhost:7860**

Para acceso externo con ngrok, en otra terminal:

ngrok http 7860

# Correr con dominio

# Terminal VSC: 

docker compose run --service-ports emociones 1

# Terminal CMD:

cloudflared tunnel run tesis-tunnel

# Ver:

https://app.tesis-rivera-cristina.com
