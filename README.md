# Un modelo de lenguaje desde cero: tokenizer, preentrenamiento, embeddings y SFT

Proyecto de la Licenciatura en Tecnología Digital (UTDT, 2026), trabajo grupal.

Construimos y entrenamos un modelo de lenguaje tipo GPT pequeño (unos 6 millones de parámetros), de punta a punta, sobre el dataset
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), en Google Colab.

## Etapas

| Notebook | Qué hace |
|---|---|
| `01_tokenizer.ipynb` | Entrena un tokenizador **BPE a nivel byte** propio sobre TinyStories y compara tamaños de vocabulario. |
| `02_pretraining.ipynb` | Preentrena un **Transformer decoder** (multi-head attention, feed-forward, bloques apilados) con pérdida de próximo token y compara configuraciones (más ancho vs. más profundo). |
| `03_embeddings.ipynb` | Analiza la tabla de embeddings aprendida: similitud coseno, vecinos más cercanos y proyección 2D, comparando el modelo sin entrenar con el entrenado. |
| `04_sft.ipynb` | **Supervised fine-tuning** con TinyStories-Instruct (instrucción → cuento), incluyendo una variante con **LoRA**. |

En `img/` están algunos gráficos de resultados (barrido de vocabulario y curvas de entrenamiento).

Los pesos entrenados (checkpoints `.pt`) no están en el repositorio por su tamaño.

**Tecnologías:** Python, PyTorch, Hugging Face `tokenizers` y `datasets`, NumPy, Matplotlib, Google Colab (GPU T4).
