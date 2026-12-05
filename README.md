# zrenie: классификация источника русскоязычной страницы

Публичный репозиторий: https://github.com/dank0rr/zrenie-ocr-domains

Учебный проект по компьютерному зрению, кейсы 1–4. По изображению целой страницы
линейный softmax-классификатор определяет источник: **YAT19, Peter, School, OldPrint**.
Признаки описывают яркость, структуру, пропорции и цвет изображения.
Проект исследует различия источников OCR/HTR-данных; текст модель не распознаёт.

Итоговая конфигурация E07: 78 признаков, стандартизация по train, Adam,
lr=0.1, L2=0.0001, seed=42, остановка по validation CE, лучшая эпоха 761.
Веса обучались на 169 страницах; validation — 36, test — 35.

| Финальная проверка | Значение |
|---|---:|
| Верные ответы | 34 / 35 |
| Accuracy | 0.971429 |
| Macro-F1 | 0.962222 |
| Balanced accuracy | 0.950000 |
| Cross-entropy (clip=1e-15) | 0.993615 |
| Brier score (сумма по классам) | 0.058219 |

Это повторная проверка **того же теста**, уже изученного в кейсах 2–3.
Нового независимого holdout нет. На пяти страницах Peter recall=0.8.
Ошибка `images/43_1.jpg`: Peter → YAT19 при max softmax=1.0.
Softmax не калиброван. Качество не доказывает перенос на новые книги/авторов,
качество OCR или пригодность источника для обучения HTR.

## Установка

Рекомендуется Python **3.12**. Финальная локальная проверка: Python 3.12.14,
NumPy 2.3.5, Pillow 13.0.0. GPU не требуется. Команды выполняются из корня проекта.

```bash
python -m venv .venv
```

Активация Windows PowerShell: `.venv\Scripts\Activate.ps1`.
Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/verify.py --checksums
python scripts/evaluate.py --check-reference
```

Эти команды работают без загрузки датасетов после установки зависимостей.
Сохранённые `data/features.npz` (~109 КБ), `data/pages.csv`, веса (~5 КБ)
и журналы позволяют проверить численные результаты без исходных изображений.
`results/final/` содержит зафиксированную финальную проверку;
новые результаты по умолчанию пишутся в игнорируемую папку `work/`.

## Обучение и повтор экспериментов

```bash
python scripts/train.py
python scripts/evaluate.py --model work/train/model.npz --check-reference --output work/retrained-evaluation
python scripts/experiments.py
```

Первая команда обучает E07 по `configs/final.json` и сохраняет веса в
`work/train/model.npz`. Вторая проверяет их на прежнем тесте и сверяет вероятности
с E07 seed=42 кейса 3 (допуск 1e-12). Третья повторяет 16 конфигураций × 5 seeds
из `configs/experiments.json` и сохраняет полные журналы в `work/experiments/`.
Выбор: средний validation macro-F1 по убыванию, CE по возрастанию, число признаков,
ID. Выбор записывается до расчёта test. Пять seeds изменяют только инициализацию.
Для нестандартного расположения доступны `--data`, `--output`, `--config`/`--plan`.
Результаты и веса из предыдущих кейсов не перезаписываются.

## Инференс

На готовых признаках, без изображения:

```bash
python scripts/infer.py --features data/features.npz --split test --output work/inference.json
```

На собственной полной странице:

```bash
python scripts/infer.py --image /path/to/page.jpg --output work/page.json
```

Укажите существующий путь вместо `/path/to/page.jpg`.
Результат — JSON с меткой и четырьмя softmax-значениями.
Вход должен быть полной страницей из одного из четырёх известных доменов.
Отдельного класса неизвестного источника и отказа от ответа нет.
Уменьшенные картинки в `examples/` — иллюстрации: их признаки отличаются от оригиналов.

## Данные и восстановление из оригиналов

| Класс | Исходный набор | Train / val / test |
|---|---|---:|
| YAT19 | [YAT-19](https://huggingface.co/datasets/konstantinkozhin/YAT-19) | 36 / 12 / 12 |
| Peter | [Digital Peter](https://huggingface.co/datasets/ai-forever/Peter) | 48 / 7 / 5 |
| School | [School Notebooks RU](https://huggingface.co/datasets/ai-forever/school_notebooks_RU) | 49 / 5 / 6 |
| OldPrint | [Russian Old Orthography OCR](https://huggingface.co/datasets/nevmenandr/russian-old-orthography-ocr) | 36 / 12 / 12 |

Выбрано по 60 страниц каждого источника. YAT19 отобран из первого архива
`Images/images 0.zip` (5000 изображений), а не из всей коллекции.
Выбор по SHA256 строки `42:<domain>:<source_member>`, первые 60 значений по возрастанию.
У Peter/School сохранены официальные части; YAT19/OldPrint поделены 60/20/20
после сортировки по тому же ключу. Точные строки, пути и SHA256 каждой страницы
содержатся в `data/pages.csv`. Версии источников закреплены в `data/sources.lock.json`.
`group_id` здесь — идентификатор страницы, независимость книг/авторов не установлена.

Чтобы восстановить признаки с нуля (нужны сеть и место для 240 оригиналов):

```bash
python scripts/download_data.py
python scripts/prepare.py --compare data/features.npz
python scripts/train.py --data work/prepared --output work/raw-train
python scripts/evaluate.py --data work/prepared --model work/raw-train/model.npz --check-reference --output work/raw-test
```

Загрузчик читает только нужные члены ZIP через HTTP Range и проверяет SHA256.
При отсутствии Range он завершает работу, не скачивая огромный архив целиком.
Можно самостоятельно скачать три закреплённых ZIP, назвать их `YAT19.zip`,
`Peter.zip`, `School.zip`, положить в `data/archives/` и выполнить:

```bash
python scripts/download_data.py --archives-dir data/archives
```

OldPrint загружается отдельными файлами. Повторная загрузка пропускает уже
проверенные изображения. Аннотации не нужны для классификации источника;
результаты исследования разметки описаны в итоговом отчёте.
Извлечение: EXIF transpose → RGB → 256×256 BILINEAR → 78 признаков float64.
Сжатие в квадрат намеренно сохранено для воспроизведения исходного метода.
`prepare.py --compare` допускает расхождение признаков до 1e-10.
Другие версии Pillow могут изменить ресайз; тогда не выдавайте изменённые признаки
за точное воспроизведение и повторите обучение/оценку с записью версий.
Финальная проверка кейса 4 выполнена по сохранённым признакам: заново все оригиналы
не загружались и не декодировались. Сетевой загрузчик проверен на локальном ZIP
и контроле хешей; новый полный сетевой прогон в кейсе 4 не выполнялся.

## Материалы

- `scripts/` — загрузка, подготовка, обучение, эксперименты, инференс, оценка и сверка.
- `configs/` — финальная конфигурация и план 80 запусков.
- `models/final_model.npz` — небольшой итоговый checkpoint; внешняя ссылка не нужна.
- `results/case3/comparison.csv` — сравнение всех конфигураций.
- `results/case3/metrics.json`, `predictions_all.csv` — исходные 80 запусков и 2800 ответов.
- `results/final/metrics.csv`, `per_class.csv`, `predictions.csv` — финальные показатели.
- `examples/` — верные и ошибочный примеры с происхождением.
- [Корнев_Абышкин_КИ23-12Б_Кейс№4.docx](%D0%9A%D0%BE%D1%80%D0%BD%D0%B5%D0%B2_%D0%90%D0%B1%D1%8B%D1%88%D0%BA%D0%B8%D0%BD_%D0%9A%D0%9823-12%D0%91_%D0%9A%D0%B5%D0%B9%D1%81%E2%84%964.docx) — актуальный итоговый отчёт: метод, эксперименты, метрики, ограничения и вклад команды.
- `.github/workflows/verify.yml` — автоматическая сверка и повтор обучения в GitHub Actions.
- `checksums.sha256` — контрольные суммы распространяемых файлов.

## Получение проекта с GitHub

```bash
git clone https://github.com/dank0rr/zrenie-ocr-domains.git
cd zrenie-ocr-domains
```

Далее выполните установку и команды проверки, приведённые выше.
Исходные датасеты, архивы, окружение, новые вычисления и секреты исключены
через `.gitignore`. Включены только небольшие признаки, веса и отчётные иллюстрации.
В итоговом отчёте указаны публичный адрес проекта и успешная проверка GitHub Actions.
При изменении распространяемых файлов обновляйте `checksums.sha256`;
сам файл сумм и каталоги `.git/`, `work/` в него не входят.

## Команда

**Даниил Корнев** — подготовка данных, код признаков, обучение и инференс,
конфигурации, зависимости и упаковка воспроизводимого проекта.
**Никита Абышкин** — сравнение экспериментов, метрики, анализ ошибок и примеров,
итоговые выводы и оформление отчёта. Финальная проверка и согласование — совместно.
