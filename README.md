# Laboratorio No. 5: Q-Learning en Frozen Lake

## Universidad del Valle de Guatemala
**Departamento de Ciencias de la Computación**  
**Inteligencia Artificial - Sección 10**

---
## Descripción del Proyecto

Este laboratorio implementa el algoritmo **Q-Learning** para resolver el ambiente **Frozen Lake** de la librería Gymnasium. El objetivo es que un agente aprenda de forma autónoma a navegar sobre un lago congelado resbaladizo para llegar a la meta sin caer en los agujeros.

## Instalación y Configuración

### Requisitos

Instalar las dependencias necesarias:

```bash
pip install -r requirements.txt
```

O manualmente:

```bash
pip install "gymnasium[toy-text]" numpy matplotlib
```

### Estructura del Proyecto

```
CC3085-LAB-5/
├── task2.ipynb                  # Notebook principal con implementación
├── q_table_frozen_lake.npy      # Tabla Q entrenada (generada tras ejecución)
├── requirements.txt             # Dependencias del proyecto
└── README.md                    # Este archivo
```

---

## Contenido del Notebook

### Task 2.1 - Instalación e Inicialización del Entorno

1. **Instalación de Gymnasium**
   - Librería para ambientes de Reinforcement Learning
   - Incluye pygame para renderizado visual

2. **Inicialización del entorno FrozenLake-v1**
   ```python
   env = gym.make('FrozenLake-v1', is_slippery=True, render_mode='rgb_array')
   ```
   - `is_slippery=True`: El hielo resbala (entorno estocástico)
   - `render_mode='rgb_array'`: Para visualización gráfica

3. **Exploración del espacio**
   - Número de estados: 16 (grid 4x4)
   - Número de acciones: 4 (Izquierda, Abajo, Derecha, Arriba)

### Task 2.2 - Implementación del Algoritmo Q-Learning

1. **Inicialización de la Tabla Q**
   - Matriz de 16 estados × 4 acciones inicializada en ceros
   - Q(s,a) representa la utilidad esperada de tomar la acción a en el estado s

2. **Definición de Hiperparámetros**
   ```python
   learning_rate = 0.1         # α: Tasa de aprendizaje
   discount_factor = 0.99      # γ: Factor de descuento
   epsilon_start = 1.0         # Epsilon inicial (100% exploración)
   epsilon_min = 0.01          # Epsilon mínimo (1% exploración)
   epsilon_decay = 0.995       # Factor de decaimiento por episodio
   n_episodes = 10000          # Número de episodios de entrenamiento
   ```

3. **Función Epsilon-Greedy**
   - Implementa el balance entre exploración y explotación
   - Selecciona acción aleatoria con probabilidad ε
   - Selecciona mejor acción según Q-Table con probabilidad (1-ε)

4. **Bucle de Entrenamiento**
   - 10,000 episodios de entrenamiento
   - En cada paso:
     1. Elegir acción usando epsilon-greedy
     2. Ejecutar acción y observar resultado
     3. Actualizar Q(s,a) usando la ecuación de Q-Learning
     4. Actualizar estado actual
   - Decaimiento gradual de epsilon
   - Registro de recompensas por episodio para análisis

5. **Visualizaciones del Entrenamiento**
   - Gráfica de recompensas (promedio móvil)
   - Gráfica de decaimiento de epsilon

### Task 2.3 - Evaluación del Agente Entrenado

1. **Evaluación sin exploración (ε=0)**
   - 10 episodios de prueba usando política puramente codiciosa
   - Cálculo de win rate (tasa de éxito)
   - Recompensa promedio y número de pasos

2. **Visualización Gráfica con Animación**
   - Captura de fotogramas del juego
   - Animación interactiva inline con controles play/pause
   - Muestra paso a paso las acciones del agente

3. **Mapas de Política**
   - **Mapa de texto**: Muestra la mejor acción en cada estado con flechas ASCII
   - **Heatmap**: Visualiza los valores Q máximos por estado
   - **Mapa con flechas**: Política óptima visualizada sobre el grid con colores

4. **Guardado de la Tabla Q**
   - Se guarda en `q_table_frozen_lake.npy` para uso futuro
   - Puede cargarse posteriormente sin necesidad de re-entrenar

---

## Cómo Ejecutar

1. **Abrir el notebook**
   ```bash
   jupyter notebook task2.ipynb
   ```

2. **Ejecutar las celdas en orden:**
   - Instalar dependencias (solo primera vez)
   - Importar librerías
   - Inicializar entorno
   - Entrenar el agente (10,000 episodios - toma algunos minutos)
   - Evaluar y visualizar resultados

3. **Visualizar la animación:**
   - La celda de visualización gráfica puede ejecutarse múltiples veces
   - Debido a que el hielo es resbaladizo, el resultado varía en cada ejecución

---

## Resultados Esperados

### Métricas de Entrenamiento

- **Win Rate**: Porcentaje de victorias en episodios de prueba (varía según el entrenamiento)
- **Convergencia**: Las recompensas promedio deben estabilizarse después de varios miles de episodios
- **Epsilon final**: ~0.01 (1% de exploración residual)

### Política Aprendida

La tabla Q converge a valores que guían al agente:
- Estados cercanos a la meta tienen valores Q altos
- Estados con agujeros cercanos tienen valores Q bajos
- El agente aprende rutas que maximizan probabilidad de llegar a la meta

### Visualizaciones Generadas

1. **Gráfica de progreso**: Muestra mejora de recompensas durante entrenamiento
2. **Gráfica de epsilon**: Decaimiento gradual de exploración
3. **Heatmap de valores Q**: Colores indican qué estados son más valiosos
4. **Animación del episodio**: Visualización interactiva del agente navegando
5. **Mapa de política**: Flechas muestran la acción óptima en cada estado

---

## Análisis y Conclusiones

### 1. Q-Learning (Off-Policy)

- **Ventaja**: No necesita modelo del entorno (model-free)
- **Característica clave**: Usa max Q(s',a') independiente de la política de exploración
- **Convergencia**: Bajo ciertas condiciones, converge a Q\*(s,a) óptimo

### 2. Epsilon-Greedy

- **Fase inicial**: Alta exploración para descubrir el espacio de estados
- **Fase final**: Alta explotación del conocimiento adquirido
- **Decaimiento gradual**: Transición suave entre fases

### 3. Bootstrapping

- Actualización inmediata usando estimados (no espera fin de episodio)
- Menor varianza que Monte Carlo
- Posible sesgo inicial que disminuye con el entrenamiento

### 4. Diferencias con Otros Algoritmos

| Algoritmo | Tipo | Actualización |
|-----------|------|---------------|
| **Q-Learning** | Off-policy | max Q(s',a') - independiente de política |
| **SARSA** | On-policy | Q(s',a') - con a' elegida por política actual |
| **Monte Carlo** | On-policy | Espera hasta fin de episodio |

### 5. Desafíos de Frozen Lake

- **Estocasticidad**: `is_slippery=True` hace las acciones impredecibles
- **Exploración necesaria**: Sin suficiente exploración, el agente puede no encontrar la meta
- **Balance delicado**: Demasiada exploración impide convergencia; muy poca impide descubrir rutas óptimas

---

## Referencias

- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [Frozen Lake Environment](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)
- Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction
- Material de clase 

## Notas

- El entrenamiento de 10,000 episodios toma aproximadamente 1-2 minutos
- Los resultados varían en cada ejecución debido a la inicialización aleatoria y estocasticidad del entorno
- La tabla Q se guarda automáticamente al final para evitar re-entrenamientos
- Para mejores resultados, asegurar que epsilon decay permita suficiente exploración inicial

### Autores
- Nadissa Vela - 23764
- Cristian Túnchez - 231359
