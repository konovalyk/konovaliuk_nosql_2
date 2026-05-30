# NoSQL Lab 2 — Semantic Search з Pinecone

Семантичний пошук по наукових статтях arXiv з використанням Pinecone, `allenai/specter2_base`, chunking та гібридного пошуку (BM25 + RRF).

## Налаштування

1. Зареєструватися на [pinecone.io](https://pinecone.io) (Starter tier).
2. Створити API-ключ і зберегти у `.env` (файл не комітиться):

```
PINECONE_API_KEY=your-api-key-here
```

3. Встановити залежності:

```bash
pip install -r requirements.txt
```

4. Завантажити датасет arXiv через Kaggle:

```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
# покласти arxiv-metadata-oai-snapshot.json у arxiv/
```

5. Запускати скрипти з кореня проєкту (**основна вибірка за завданням — `sequential`**):

```bash
python scripts/01_prepare_data.py
python scripts/02_embed.py          # або notebooks/colab_embed_specter2_gpu.ipynb (GPU)
python scripts/03_load_to_pinecone.py
python scripts/03_load_to_pinecone.py --dataset sequential   # те саме (default)
python scripts/04_search.py
python scripts/05_chunking.py
python scripts/05.1_chunk_search.py
python scripts/06_hybrid_search.py
python scripts/06_hybrid_search.py --dataset sequential    # те саме (default)
```

Шляхи до даних і індексів зібрані в [`scripts/dataset_config.py`](scripts/dataset_config.py):

| `--dataset` | Parquet | Embeddings | Pinecone index |
|-------------|---------|------------|----------------|
| `sequential` (за завданням) | `data/arxiv_subset.parquet` | `embeddings/embeddings.npy` | `arxiv-papers` |
| `random` (додатковий експеримент) | `data/arxiv_subset_random.parquet` | `embeddings/embeddings_random.npy` | `arxiv-papers-random` |

**Додатковий експеримент (random sampling):**

```bash
python scripts/01_prepare_data_random.py
python scripts/02_embed.py --dataset random   # або Colab GPU для random parquet
python scripts/03_load_to_pinecone.py --dataset random
python scripts/06_hybrid_search.py --dataset random
```

> **Примітка про вибірку `sequential`:** `01_prepare_data.py` бере перші 10 000 валідних записів з JSONL — усі з 2007 року (див. скрін `prepare_data.png`). Через це запити на кшталт «BERT fine-tuning» знаходять фізичні «fine-tuning», а не NLP. Random-вибірка (`01_prepare_data_random.py`, reservoir sampling, seed=42) покриває різні роки — див. розділ нижче.

---

## Частина 1 — Підготовка даних і вибір інструментів

### 1.1. Завантаження і підготовка датасету

Скрипт: [`scripts/01_prepare_data.py`](scripts/01_prepare_data.py)

![Вивід 01_prepare_data](screnshots/prepare_data.png)

### 1.2. Вибір інструментів

#### 1. Чим Pinecone відрізняється від Qdrant і Chroma?

**Pinecone** — managed SaaS з пропрієтарною ліцензією. Інфраструктуру, масштабування та відмовостійкість бере на себе провайдер. Продуктивність висока на великих обсягах, фільтрація метаданих зручна. Обрав би Pinecone, коли потрібно швидко вивести RAG або AI-пошук у production, команда мала і немає DevOps, а навантаження вже реальне. Мінус — vendor lock-in і зростання вартості з обсягом даних.

**Qdrant** — open-source (Apache 2.0), self-hosted або Qdrant Cloud. Rust-реалізація, дуже швидкий approximate nearest neighbor search, потужна фільтрація. Обрав би Qdrant, коли потрібен контроль над інфраструктурою, on-premise або суворі вимоги безпеки, а також коли хочеться оптимізувати витрати на великих кластерах. Мінус — складніше розгортання і підтримка.

**Chroma** — embedded / server mode, мінімальна інфраструктура, open-source. Зручний для MVP, ноутбуків і LangChain-експериментів до ~1 млн векторів. Обрав би Chroma для локальних прототипів і навчальних проєктів. Мінус — обмежене масштабування і слабша фільтрація порівняно з Pinecone/Qdrant.

#### 2. Чому specter2_base, а не all-MiniLM-L6-v2?

`allenai/specter2_base` спеціалізована на наукових текстах. На HuggingFace зазначено:

> SPECTER2 has been trained on over 6M triplets of scientific paper citations. Post that it is trained with additionally attached task format specific adapter modules on all the SciRepEval training tasks.
>
> Task Formats trained on: Classification, Regression, Proximity (Retrieval), Adhoc Search

Універсальна `all-MiniLM-L6-v2` добре працює на загальних текстах, але не оптимізована під citation graphs і наукову термінологію arXiv. Для пошуку схожих статей за title+abstract specter2 дає семантично точніші embeddings.

#### 3. Рекомендована метрика схожості і важливість для індексу

У картці моделі прямо не названо «cosine», але SPECTER2 Base з proximity adapter призначений для nearest neighbor retrieval — тобто для пошуку найближчих документів у векторному просторі. При створенні індексу Pinecone ми обрали `metric="cosine"` і нормалізували embeddings (`normalize_embeddings=True`), щоб ранжування в індексі збігалося з тим, як модель навчена порівнювати документи. Якщо індекс будується під одну метрику, а запити обчислюються іншою, nearest neighbors «зміщуються» і якість retrieval падає.

### 1.3. Отримання ембеддингів

Реалізовано **два способи** генерації embeddings для `allenai/specter2_base` — обидва дають той самий формат виходу (`*.npy`, dim=768, `normalize_embeddings=True`), відрізняється лише середовище виконання.

#### Локально (CPU)

Скрипт: [`scripts/02_embed.py`](scripts/02_embed.py)

```bash
python scripts/02_embed.py                      # sequential
python scripts/02_embed.py --dataset random     # random
```

Підходить для невеликих прогонів і перевірки пайплайну. На CPU encode 10 000 статей займає помітно більше часу через відсутність GPU-прискорення.

![Вивід 02_embed](screnshots/embed.png)

#### Google Colab (GPU)

Ноутбук: [`notebooks/colab_embed_specter2_gpu.ipynb`](notebooks/colab_embed_specter2_gpu.ipynb)

Той самий алгоритм, що в `02_embed.py` (`title + " [SEP] " + abstract`, batch=64, нормалізація), але з runtime **GPU** у Colab. CUDA значно пришвидшує завантаження моделі та batch-encode — зручно для sequential і random вибірок, якщо локально немає відеокарти або потрібно швидше отримати `embeddings.npy` / `embeddings_random.npy`. Parquet завантажується в Colab (наприклад у `/content/data/`), готовий `.npy` скачується назад у `embeddings/` локального проєкту.

#### Чому cosine similarity = dot product для нормалізованих embeddings?

Косинусна схожість: cos(a, b) = (a·b) / (||a|| · ||b||). Після L2-нормалізації ||a|| = ||b|| = 1, знаменник стає 1, і cos(a, b) = a·b. Тому для одиничних векторів dot product і cosine дають однакове ранжування. Це дозволяє використовувати швидший inner-product пошук без втрати якості.

---

## Частина 2 — Завантаження даних і метадані

Скрипт: [`scripts/03_load_to_pinecone.py`](scripts/03_load_to_pinecone.py)

Індекс `arxiv-papers` (dim=768, metric=cosine, AWS us-east-1):

![Завантаження в Pinecone](screnshots/load_to_pinecone.png)

![Статистика індексу](screnshots/load_to_pinecone_1.png)

### Чому abstract обрізається до 500 символів?

Pinecone обмежує сумарний розмір метаданих одного вектора до **40 KB**. Повна анотація arXiv може бути довшою за кілька тисяч символів, а разом із title, authors, year і category легко наблизитися до ліміту. Тому в метадані зберігаємо скорочений abstract (500 символів) для попереднього перегляду в результатах пошуку, а повний текст залишається в `data/arxiv_subset.parquet` і підтягується за `arxiv_id` / індексом рядка після пошуку.

---

## Частина 3 — Пошукові запити

Скрипт: [`scripts/04_search.py`](scripts/04_search.py)

### Чистий семантичний пошук

![Семантичний пошук](screnshots/semantic_serch.png)

### Пошук з фільтрацією

![Пошук з фільтрами](screnshots/filter_serch.png)

Приклад A (RL, cs.LG, останні 5 років) обмежує видачу нещодавніми ML-статтями. Приклад B (до 2015 року) показує старіші фундаментальні роботи. Фільтри змінюють множину кандидатів до ранжування, тому топ-5 може суттєво відрізнятися.

### Порівняння метрик схожості

![Cosine similarity](screnshots/cosine_sim.png)

![Dot product](screnshots/dot_product.png)

![L2 distance](screnshots/l2_distance.png)

![Порівняння метрик](screnshots/comparing_similarity_metrics.png)

#### Чи збігаються top-5 для cosine і dot product і чому?

Так, збігаються. У `02_embed.py` і `04_search.py` використовується `normalize_embeddings=True`, тому всі вектори мають одиничну довжину. Для таких векторів cosine(a, b) = a·b, отже порядок документів за спаданням схожості ідентичний для обох метрик. На скріншотах top-5 індекси для cosine і dot product збігають.

#### Чи відрізняються результати для L2 і чому?

Для нормалізованих векторів top-5 для L2 distance також збігається з cosine/dot. Математично: ||a − b||² = ||a||² + ||b||² − 2(a·b) = 2 − 2·cos(a, b) при ||a|| = ||b|| = 1. Менша L2-відстань ↔ вищий cosine, тому ранжування монотонно еквівалентне. L2 «інвертована» (менше = краще), але порядок той самий.

#### Що сталося б, якби embeddings не були нормалізовані?

Без нормалізації dot product favours довші вектори (більша норма → більший скалярний добуток навіть при слабшому куті). Cosine компенсує довжину, тому dot і cosine давали б **різне** top-5. L2 distance також зміниться, бо ||a|| і ||b|| більше не константа 1. Для specter2 + Pinecone cosine index нормалізація — обов'язкова умова коректного retrieval.

---

## Частина 4 — Chunking

Скрипти: [`scripts/05_chunking.py`](scripts/05_chunking.py), [`scripts/05.1_chunk_search.py`](scripts/05.1_chunk_search.py)

### Завантаження чанків

![Chunking і upload](screnshots/chanking.png)

### Пошук по чанках

![Chunk search — BERT fine-tuning](screnshots/chunk_search_BERT_fine_tuning.png)

![Chunk search — Yann LeCun](screnshots/chunk_search_Yann_LeCun.png)

![Chunk search — emotions from text](screnshots/chank_saerch_making_computers.png)

#### Яка стратегія дає більш осмислені чанки?

Semantic chunking дає більш осмислені чанки. Він групує цілі речення до ліміту ~200 слів, зберігаючи локальний зміст. Fixed-size chunking ріже текст через фіксовану кількість слів (200) з overlap 50, не поважаючи межі речень. У результаті semantic-чанки краще відображають тему фрагмента в embedding.

#### Чи є випадки розрізаних речень і як це впливає на embeddings?

Так, у fixed-size chunking речення можуть бути розрізані посередині: перша половина в одному чанку, друга — в наступному. Модель бачить неповний синтаксичний і семантичний контекст, тому embedding такого чанка може бути менш точним. Semantic chunking мінімізує цю проблему, групуючи повні речення; лише надто довгі речення fallback-ом ріжуться fixed-стратегією.

#### Як overlap впливає на кількість чанків і покриття?

Overlap (у нас 50 слів при розмірі 200) збільшує покриття тексту на межах чанків: важлива інформація біля розрізу потрапляє в обидва сусідні чанки. Ціна — більше чанків, більше embeddings і вища вартість індексації/пошуку. Замалий overlap → втрата контексту на стиках; занадто великий → майже дубльовані чанки без додаткової цінності.

---

## Частина 5 — Гібридний пошук

Скрипт: [`scripts/06_hybrid_search.py`](scripts/06_hybrid_search.py)  
За замовчуванням: `--dataset sequential` → індекс `arxiv-papers`.

### Sequential вибірка (за завданням, переважно 2007 р.)

![Hybrid — BERT fine-tuning](screnshots/hybrid_saerch_BERT_fine_tuning.png)

![Hybrid — Yann LeCun](screnshots/hybrid_saerch_Yann_LeCun.png)

![Hybrid — emotions from text](screnshots/hybrid_saerch_making_computers.png)

### Порівняльна таблиця методів пошуку (sequential)

Top-1 результат для кожного запиту і методу:

| Запит | BM25 #1 | Vector (Pinecone) #1 | Hybrid RRF #1 |
|-------|---------|----------------------|---------------|
| BERT fine-tuning | 0705.4387 — The NMSSM Solution to the Fine-Tuning Problem | 0704.2800 — The Fourier algebra for locally compact groupoids | 0705.4387 (з BM25) |
| Yann LeCun convolutional networks | 0704.0282 — On Punctured Pragmatic Space-Time Codes | 0705.2831 — Multiwavelength study of massive galaxies at z~2 | 0704.0282 (з BM25) |
| making computers understand human emotions from text | 0704.3662 — An Automated Evaluation Metric for Chinese Text Entry | 0706.1148 — Coherent control and decoherence of charge states in quantum dots | 0704.3662 (з BM25) |

Детальний top-5 по кожному запиту:

<details>
<summary>BERT fine-tuning</summary>

| Rank | BM25 | Vector | Hybrid RRF |
|------|------|--------|------------|
| 1 | 0705.4387 Fine-Tuning Problem (NMSSM) | 0704.2800 Fourier algebra | 0705.4387 |
| 2 | 0704.3659 Conformal dynamics | 0705.0571 Supersolidity of glasses | 0704.2800 |
| 3 | 0704.2570 Inverse Monte-Carlo | 0705.2441 Lifting points in tropical variety | 0704.3659 |
| 4 | 0705.0267 Eternal Inflation | 0704.1633 Hilbert Spaces | 0705.0571 |
| 5 | 0705.0383 String tension (lattice) | 0705.3788 Backward SDE | 0704.2570 |

</details>

<details>
<summary>Yann LeCun convolutional networks</summary>

| Rank | BM25 | Vector | Hybrid RRF |
|------|------|--------|------------|
| 1 | 0704.0282 Space-Time Codes | 0705.2831 Massive galaxies at z~2 | 0704.0282 |
| 2 | 0704.1411 Trellis-Coded Quantization | 0704.0210 Classification of superpotentials | 0705.2831 |
| 3 | 0704.1849 Scale-free networks | 0704.3499 Well displacing representations | 0704.1411 |
| 4 | 0705.1547 Percolation in networks | 0704.1860 Black Holes mass scaling | 0704.0210 |
| 5 | 0704.0197 Random Boolean networks | 0705.4670 Damped Equations | 0704.1849 |

</details>

<details>
<summary>making computers understand human emotions from text</summary>

| Rank | BM25 | Vector | Hybrid RRF |
|------|------|--------|------------|
| 1 | 0704.3662 Chinese Text Entry metric | 0706.1148 Quantum dots charge states | 0704.3662 |
| 2 | 0705.3895 Origin of Genetic Languages | 0705.1725 Kerr quasinormal modes | 0706.1148 |
| 3 | 0704.3665 Text Input Method | 0706.0083 Curves via floor diagrams | 0705.3895 |
| 4 | 0705.3319 Anchoring in financial markets | 0705.1270 Causal inference | 0705.1725 |
| 5 | 0705.4441 Philosophy and Relativity | 0705.0299 Charge transfer in superconductors | 0704.3665 |

</details>

#### Який метод дав кращий результат і чому?

Залежить від типу запиту. **BM25** виграв на «BERT fine-tuning» і «emotions from text» — знайшов документи зі словами *fine-tuning*, *text*, *language* у заголовку/abstract, хоча тематика не NLP. **Vector** дав semantically близькі, але часто irrelevant результати через обмежений корпус 2007 року без сучасних ML-статей. **Hybrid RRF** поєднує обидва списки: лідери BM25 і vector потрапляють у top-5 разом, що корисно для змішаних запитів.

#### Чи є документи в top-5 hybrid, яких немає в top-5 окремих методів?

При поточному RRF з top-5 кожного методу hybrid top-5 — це переважно чергування лідерів BM25 і vector (наприклад, для BERT: #1 BM25, #2 vector, #3 BM25, #4 vector…). Документи з rank 6–10 окремих списків не потрапляють, доки не розширити retrieval pool (у скрипті `RETRIEVAL_K=10` для RRF, вивід top-5). При ширшому пулі hybrid може підняти документ, який був #7 у BM25 і #8 у vector, але відсутній у top-5 кожного окремо.

#### Як зміна k в RRF впливає на видачу (k=60 vs k=1)?

RRF score = Σ 1/(k + rank). При **k=60** (стандарт) верхні позиції обох списків мають схожий ваговий внесок: rank 1 → 1/61, rank 5 → 1/65. При **k=1** rank 1 домінує (1/2), а rank 10 майже не впливає (1/11). Менший k робить fusion агресивнішим до абсолютних лідерів кожного методу; більший k — рівнішим і терпимішим до документів з середніх позицій обох списків.

---

### Додатковий експеримент: sequential vs random

**Мета:** показати, що домінування 2007 року в результатах sequential-вибірки — наслідок способу відбору даних (перші 10k записів з JSONL), а не «найрелевантніший рік».

| | Sequential | Random |
|---|------------|--------|
| Скрипт підготовки | `01_prepare_data.py` | `01_prepare_data_random.py` |
| Parquet | `data/arxiv_subset.parquet` | `data/arxiv_subset_random.parquet` |
| Embeddings | `embeddings/embeddings.npy` | `embeddings/embeddings_random.npy` |
| Pinecone index | `arxiv-papers` | `arxiv-papers-random` |
| Роки | **лише 2007** (10 000 статей) | **1991–2026** (reservoir sampling, seed=42) |

**Команди:**

```bash
python scripts/03_load_to_pinecone.py --dataset random
python scripts/06_hybrid_search.py --dataset random
```

#### Завантаження random-корпусу в Pinecone

![Завантаження random у Pinecone](screnshots/load_to_pinecone_random.png)

На скріні: індекс `arxiv-papers-random` створено, 10 000 векторів (768 dim), роки **min=1991, max=2026**. Розподіл неоднорідний — більше статей у 2020–2025 (наприклад, 964 у 2025, 814 у 2024), що відповідає зростанню arXiv і випадковому відбору з усього snapshot.

#### Гібридний пошук по random-корпусу

![Hybrid random — BERT fine-tuning](screnshots/hybrid_saerch_BERT_fine_tuning_random.png)

![Hybrid random — Yann LeCun](screnshots/hybrid_saerch_Yann_LeCun_random.png)

![Hybrid random — emotions from text](screnshots/hybrid_saerch_making_computers_random.png)

#### Порівняння top-1 Hybrid RRF: sequential vs random

| Запит | Sequential (`arxiv-papers`, 2007) | Random (`arxiv-papers-random`) |
|-------|-----------------------------------|--------------------------------|
| BERT fine-tuning | 0705.4387 — Fine-Tuning Problem (фізика) | **2104.05501** — Fine-Tuning Transformers for COVID-19 in Tweets (2021) |
| Yann LeCun convolutional networks | 0704.0282 — Space-Time Codes (не CNN) | **2002.07754** — Computational optimization of CNNs (2020) |
| making computers understand human emotions from text | 0704.3662 — Chinese Text Entry metric | **2401.04655** — DepressionEmo: depression emotions dataset (2024) |

#### Детальне порівняння по запитах (Hybrid RRF top-3)

<details>
<summary>BERT fine-tuning</summary>

| Rank | Sequential | Random |
|------|------------|--------|
| 1 | 0705.4387 Fine-Tuning Problem (фізика, 2007) | 2104.05501 Fine-Tuning Transformers for COVID-19 (2021) |
| 2 | 0704.2800 Fourier algebra (2007) | 2110.02129 Q-learning in gridworlds (2021) |
| 3 | 0704.3659 Conformal dynamics (2007) | 2012.15701 BinaryBERT Quantization (2020) |

</details>

<details>
<summary>Yann LeCun convolutional networks</summary>

| Rank | Sequential | Random |
|------|------------|--------|
| 1 | 0704.0282 Space-Time Codes (2007) | 2002.07754 Optimization of CNNs (2020) |
| 2 | 0705.2831 Massive galaxies (2007) | 1204.3968 CNN for House Numbers (2012) |
| 3 | 0704.1411 Trellis-Coded Quantization (2007) | 2302.12505 Spatial Bias for Neural Networks (2023) |

</details>

<details>
<summary>making computers understand human emotions from text</summary>

| Rank | Sequential | Random |
|------|------------|--------|
| 1 | 0704.3662 Chinese Text Entry (2007) | 2401.04655 DepressionEmo emotions (2024) |
| 2 | 0706.1148 Quantum dots (2007) | 2104.13327 Arthur ECA communication (2021) |
| 3 | 0705.3895 Genetic Languages (2007) | 2206.12262 Emoji sentiment analysis (2022) |

</details>

#### Спостереження та аналіз

**1. Вплив вибірки на релевантність.** На sequential-корпусі всі три demo-запити повертають статті 2007 року з випадковими збігами по окремих словах (*fine-tuning*, *networks*, *text*), але без тематичного зв'язку з NLP/CNN/sentiment. На random-корпусі ті самі запити знаходять **реальні ML/NLP статті**: BERT fine-tuning → трансформери та BinaryBERT; LeCun/CNN → оптимізація згорткових мереж і класифікація MNIST-подібних задач; emotions → DepressionEmo, affective computing, sentiment analysis. Це підтверджує: якість пошуку залежить від репрезентативності корпусу не менше, ніж від методу.

**2. BM25 vs vector на random-корпусі.** BM25 стабільно ловить точні терміни: *BERT*, *fine-tuning*, *convolutional*, *emotions*. Vector на random-корпусі часто релевантніший, ніж на sequential: для emotions vector #2 — *Deep learning for affective computing* (2018), що semantically близько до запиту. Для BERT vector top-5 містить RL/LLM статті (Q-learning, Test-Time Compute) — semantically «ML», але не про BERT; тут BM25 точніший.

**3. Hybrid RRF на random.** Fusion чергує лідерів обох методів: для emotions hybrid #1 = BM25 #1 (DepressionEmo), #2 = vector #1 (Arthur ECA). Для Yann LeCun hybrid #1 (2002.07754) — єдиний документ у **top-2 обох** списків (BM25 #1, vector #2), тому RRF підняв його з максимальним зведеним score (0.0325). Це демонструє силу hybrid: документ, сильний і за ключовими словами, і за змістом, потрапляє на перше місце.

**4. Роки в результатах.** Sequential: 100% результатів — 2007. Random: 2012–2024 залежно від запиту — modern NLP/CV/sentiment статті. Домінування одного року в sequential-видачі було **артефактом даних**, а не властивістю алгоритму пошуку.

**5. Висновок для звіту.** Основна вибірка (`sequential`) відповідає букві завдання TASK (перші 10k записів). Random-експеримент показує, що при репрезентативному корпусі BM25, vector і hybrid працюють так, як очікується на повному датасеті: точні терміни → BM25, перефразування → vector, змішані запити → RRF. У production зазвичай індексують **весь корпус**, а не 10k-вибірку, тому питання sequential vs random там не актуальне. Для **навчальної** роботи, як у цій лабораторній, random sampling корисніший: він знімає зміщення «лише 2007 рік» і дозволяє наочно порівняти поведінку алгоритмів пошуку, а не артефакти відбору даних.

---

## Частина 6 — Аналіз і висновки

### 1. Семантичний пошук vs BM25

**BM25 виграв**, коли запит містить рідкісні терміни, що буквально зустрічаються в тексті. На **sequential**-корпусі (2007) «BERT fine-tuning» знайшов *The NMSSM Solution to the Fine-Tuning Problem* — слово *fine-tuning* у заголовку, але тема фізика. На **random**-корпусі той самий запит дав *Fine-Tuning Transformers for COVID-19 in Tweets* (2021) і *BinaryBERT* (2020) — справжні NLP-статті. Аналогічно «emotions from text» на sequential → *Chinese Text Entry*; на random → *DepressionEmo* (2024) і *affective computing* (2018).

**Семантичний (vector) пошук виграв**, коли запит описує концепцію без точних термінів корпусу. На random-корпусі для emotions vector знайшов *Deep learning for affective computing* і *Arthur ECA* — semantically близько до «розуміння емоцій з тексту». На sequential «teaching machines to recognize objects in pictures» знайшов *symbolic sensors* і *classification* — ближче до CV, ніж BM25 за ключовими словами.

**Правило:** точні терміни, імена, абревіатури → BM25; концептуальні/перефразовані запити → vector; production RAG → hybrid (RRF).

### 2. Вплив розміру чанка

**Занадто маленький чанк (10–15 слів):** embedding описує лише фрагмент речення, втрачається контекст. Пошук повертає шумні збіги по окремих словах.

**Занадто великий (500+ слів):** один embedding «усреднює» кілька тем абстракту, знижується precision — релевантний фрагмент губиться серед нерелевантного тексту в тому ж чанку.

**Оптимум** залежить від задачі: для arXiv abstract достатньо 150–250 слів (як у нашому скрипті). Для PDF/книг потрібен adaptive chunking з overlap.

### 3. Невідповідна метрика (euclidean index + normalized vectors)

Якщо індекс Pinecone створити з `metric="euclidean"`, а embeddings нормалізовані до одиничної довжини, mathematically L2 і cosine все ще монотонно пов'язані:

||a − b||² = 2 − 2·cos(a, b)  при ||a|| = ||b|| = 1

Nearest neighbors за L2 = nearest neighbors за cosine. Але semantically scores інтерпретуються інакше (distance vs similarity), і якщо хтось порівнює Pinecone euclidean scores з локальним cosine — можлива плутанина. Для specter2 з нормалізацією коректний вибір — **cosine** (або dot product на нормалізованих векторах).

