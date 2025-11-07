# Proyecto: Detección, Tracking y OCR de Matrículas con YOLOv11

Este proyecto corresponde a las prácticas 4 y 4b de Visión por Computador que implementa un sistema completo para:
1.  **Entrenar** un modelo YOLOv11 personalizado para la detección de matrículas.
2.  **Procesar** un vídeo para detectar y *trackear* (seguir) matrículas, personas y coches.
3.  **Anonimizar** el vídeo difuminando las matrículas detectadas.
4.  **Contar** los objetos únicos (personas, coches, matrículas) que aparecen en el vídeo.
5.  **Extraer** imágenes de las matrículas únicas para su posterior análisis.
6.  **Realizar una comparativa** detallada entre `EasyOCR` y `PaddleOCR` para determinar el mejor motor de reconocimiento de caracteres.

## Autores
- Jesús Santacruz Martín-Delgado
- Roberto Tejero Martín

## Configuración del Entorno (Conda)

### Requisitos Previos
- **Anaconda** o **Miniconda** instalado
- **Python 3.11.5**
- **CUDA Toolkit 13.0 o superior** (opcional, para GPU - recomendado para mejor rendimiento)
  - Verificar versión con: `nvidia-smi`

### 1. Crear el Environment

```bash
# Crear el entorno desde el archivo YAML
conda env create -f environment_proyecto.yml

# Activar el entorno
conda activate VC_P4_Grupo19
```

### 2. Instalar PyTorch con CUDA (GPU)

**IMPORTANTE**: El archivo YAML instala PyTorch CPU por defecto. Para aprovechar tu GPU NVIDIA, debes reinstalar PyTorch con soporte CUDA:

```bash
# Desinstalar versión CPU
pip uninstall torch torchvision -y

# Instalar PyTorch 2.9.0 con CUDA 13.0
pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu130
```

**Nota**: Si tienes una versión diferente de CUDA o quieres verificar el comando correcto para tu sistema, consulta la página oficial de PyTorch: **[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)**

**Si no tienes GPU NVIDIA**, puedes omitir este paso y usar la versión CPU instalada por defecto.

### 3. Descargar Dataset de Entrenamiento

**IMPORTANTE**: El dataset de entrenamiento (`dataset_entrenamiento`) **NO está incluido en el repositorio** debido a su tamaño.

**Descarga el dataset desde OneDrive:**
- **Link de descarga**: [dataset_entrenamiento.zip](https://alumnosulpgc-my.sharepoint.com/:u:/g/personal/roberto_tejero101_alu_ulpgc_es/ESjnQQLvLZJBpEeQTThHUSoBFbzZRerrGdGfN5s7cavw7A?e=dstrDq)

**Instrucciones de instalación:**
1. Descarga el archivo `dataset_entrenamiento.zip` desde el link anterior
2. Descomprime el archivo ZIP
3. Coloca la carpeta `dataset_entrenamiento` en la **raíz del proyecto** (mismo nivel que `Practica_4_4b.ipynb`)

### 4. Descargar Vídeos de Ejemplo

**IMPORTANTE**: Los vídeos de ejemplo **NO están incluidos en el repositorio** debido a su tamaño.

**Descarga los vídeos desde OneDrive:**
- **Vídeo Original (antes de procesar)**: [video_ejemplo.mp4](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/roberto_tejero101_alu_ulpgc_es/ERntVCGszSlOj6Jhqb65NXMBFL3PnlisbJsM2exp1i6udg?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=odMpHq)
- **Vídeo Resultado (procesado)**: [video_resultado.mp4](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/roberto_tejero101_alu_ulpgc_es/EXDyJJSwJ2xOj9soCbx2HtgBR9ZyO_vGO1oMdFkSsGJa4w?nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJPbmVEcml2ZUZvckJ1c2luZXNzIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXciLCJyZWZlcnJhbFZpZXciOiJNeUZpbGVzTGlua0NvcHkifX0&e=0rsVMU)

**Instrucciones:**
1. Descarga el vídeo original (`video_ejemplo.mp4`) desde el primer link
2. Coloca el archivo en la **raíz del proyecto** (mismo nivel que `Practica_4_4b.ipynb`)
3. (Opcional) Descarga el vídeo de resultado para ver el procesamiento final sin ejecutar el notebook

### 5. Estructura de Carpetas Completa

Asegúrate de tener una estructura similar a la siguiente antes de ejecutar:

```
proyecto/
├── Practica_4_4b.ipynb          # Notebook principal
├── environment_proyecto.yml     # Archivo de configuración del entorno
├── yolo11n.pt                   # Modelo YOLO base (se descarga automáticamente)
├── dataset_entrenamiento/       # DESCARGAR desde OneDrive (ver sección 3)
│   ├── images/
│   │   ├── train/               # Imágenes de entrenamiento
│   │   ├── val/                 # Imágenes de validación
│   │   └── test/                # Imágenes de prueba
│   └── labels/
│       ├── train/               # Labels YOLO de entrenamiento
│       ├── val/                 # Labels YOLO de validación
│       └── test/                # Labels YOLO de prueba
├── matriculas_ocr/              # Dataset para comparativa OCR
│   ├── images/                  # Imágenes con nombre = matrícula real
│   └── labels/                  # Labels YOLO con coordenadas
├── video_ejemplo.mp4            # Vídeo original - DESCARGAR desde OneDrive (ver sección 4)
└── video_resultado.mp4          # Vídeo procesado (generado por el notebook)
```

### Notas Importantes

- **Primera Ejecución**: EasyOCR y PaddleOCR descargarán modelos adicionales (~500MB) en su primera ejecución.
- **GPU Recomendada**: El entrenamiento YOLO y el OCR funcionan significativamente más rápido con GPU.
- **Espacio en Disco**: Asegúrate de tener al menos 5GB libres para modelos, datasets y resultados.
- **Windows**: Si usas PowerShell, recuerda activar conda con `conda init powershell` primero.

---

### DEMO: Resultado Final
Un fotograma del vídeo final de salida (`video_matriculas_censuradas.mp4`), mostrando el difuminado de matrícula (rojo), el tracking de personas/coches (verde/azul) y el panel de estadísticas en la esquina.

![Resultado del procesamiento de vídeo](imagenes_readme/CapturaVideo.png)
---

## Características Principales

* **Detección de Objetos:** Utiliza **YOLOv11n** (`yolo11n.pt` en el código) para la detección de personas y coches, y un modelo YOLO personalizado entrenado para detectar matrículas.
* **Seguimiento de Objetos (Tracking):** Implementa `BoT-SORT` (a través de la función `model.track()`) para asignar un ID único a cada objeto detectado y mantener la persistencia entre fotogramas.
* **Anonimización de Vídeo:** Aplica un filtro de *blur* gaussiano sobre las matrículas detectadas para proteger la privacidad.
* **Panel de Estadísticas:** Muestra un contador en tiempo real en el vídeo con el número de objetos únicos detectados.
* **Benchmark de OCR:** Incluye un script completo para comparar la **precisión** y **velocidad** de `EasyOCR` y `PaddleOCR` en un dataset de prueba (`matriculas_ocr`).
* **Extracción y Lectura (ALPR):** Extrae las imágenes de las matrículas detectadas en el vídeo y ejecuta ambos motores de OCR sobre ellas para leer el texto.

## Flujo de Trabajo del Proyecto

El proyecto se divide en tres partes principales, ejecutadas en orden.

### 1. Entrenamiento del Modelo de Matrículas
1.  **Preparación:** Se carga un dataset (`dataset_entrenamiento`) en formato YOLO.
2.  **Configuración:** Se genera un archivo `data.yaml` con las rutas absolutas del dataset.
3.  **Entrenamiento:** Se entrena un modelo (`yolo11n.pt`) base sobre este dataset durante 50 épocas.
4.  **Resultado:** Se guarda el modelo entrenado y todos los resultados del entrenamiento en la carpeta `runs_matriculas/deteccion_matriculas/`, incluyendo:
    * **Modelo entrenado:** `runs_matriculas/deteccion_matriculas/weights/best.pt`
    * **Métricas de entrenamiento:** Archivos CSV con estadísticas por época
    * **Gráficas de rendimiento:** Curvas de precisión, recall, pérdida, etc.
    * **Ejemplos de predicciones:** Imágenes de validación con detecciones

### 2. Procesamiento y Análisis de Vídeo
1.  **Carga de Modelos:** Se cargan dos modelos:
    * `model_plate`: El modelo recién entrenado (`best.pt`).
    * `model_coco`: Un modelo `yolo11n.pt` preentrenado para detectar personas y coches.
2.  **Procesamiento (Frame a Frame):**
    * Se utiliza `model.track()` para detectar y seguir los tres tipos de objetos.
    * **Matrículas:** Se difuminan y se extrae una única imagen por cada `track_id` para el análisis OCR.
    * **Personas y Coches:** Se dibujan cajas delimitadoras (verdes y azules) con su `track_id`.
3.  **Salida:** Se genera un vídeo (`video_matriculas_censuradas.mp4`) con la anonimización y las estadísticas.

### 3. Comparativa y Aplicación de OCR
1.  **Benchmark (Prueba de Precisión):**
    * Se carga un dataset de prueba (`matriculas_ocr`).
    * Se ejecutan `EasyOCR` y `PaddleOCR` sobre cada imagen.
    * Se comparan los resultados con el valor real (el nombre del archivo).
    * Se generan estadísticas detalladas de precisión y velocidad.
2.  **Aplicación (Lectura de Vídeo):**
    * Se toman las imágenes de matrículas extraídas del vídeo (Paso 2).
    * Se ejecutan ambos motores de OCR sobre ellas.
    * Se imprimen los resultados en una tabla comparativa y se muestran los resultados graficamente.

---

## Resultados de Ejemplo

El script genera visualizaciones de los resultados del benchmark y del análisis de vídeo.

### Comparativa de OCR (Dataset de Prueba)

#### Ejemplos de Detección
Aquí se muestran ejemplos de la comparativa de `EasyOCR` vs. `PaddleOCR` en el dataset de prueba. Se puede observar el texto real (Ground Truth) contra las predicciones de cada motor.

![Ejemplos de OCR en dataset de prueba](imagenes_readme/comparativa_ocr_dataset.png)

#### Gráficas Comparativas - Dataset de Prueba
Análisis estadístico completo de la precisión, velocidad y distribución de resultados entre ambos motores de OCR.

![Gráficas comparativas OCR - Dataset](imagenes_readme/graficas_ocr_dataset.png)

---

### Lectura de Matrículas del Vídeo
Estas son las matrículas únicas extraídas del vídeo procesado, junto con las lecturas de cada motor de OCR.

![Matrículas extraídas del vídeo](imagenes_readme/comparativa_ocr_video.png)

---


