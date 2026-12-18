# Перевірка об’єднання токенів зображення на Qwen3.5-35B-A3B

Це експериментальна інтеграція. На Modalix використовуйте звичайне декодування. Повна модель 35B ще потребує наскрізної перевірки. Потокове завантаження експертів не підтримує DFlash.

Задайте в `MODEL_DIR` шлях до скомпільованого пакета з відповідними ELF експертів і записами навчених експертів у `expert_files`. Для зовнішнього сховища вкажіть його кореневий каталог у `SIMA_LLIMA_EXPERT_DIR`. Запустити модель із пакетом, що містить лише шаблони експертів, неможливо.

Виконайте кожну команду в новому сеансі з тим самим зображенням і запитом.

```bash
unset COUPANG_VISUAL_GRID
llima run "$MODEL_DIR" --image_token_merge 0
llima run "$MODEL_DIR" --image_token_merge 0.25
llima run "$MODEL_DIR" --image_token_merge 0.5
```

Для зображення 448 × 448 ці налаштування зберігають відповідно 196, 147 і 98 токенів. Порівняйте відповіді та час до появи першого токена. Візуальний енкодер і далі обробляє все зображення. Кількість груп попереднього заповнення зменшується лише тоді, коли скорочений запит перетинає межу групи. Початкову підготовку моделі й налаштування кешу описано в `tests/runtime/qwen35-moe-modalix-experiment.md`.

## Групування експертів (необов’язково)

Потрібні об’єднаний банк INT4, графи n1/n128, вибір восьми найкращих експертів на хості та об’єднане ядро декодування для восьми експертів. Після компіляції базових шаблонів виконайте команду в тому ж середовищі SDK.

- У `EXPERT_DIR` вкажіть каталог із файлами одного експерта у форматі BF16 з порядком байтів від молодшого до старшого `gate_up_proj.bin` (1024 × 2048) та `down_proj.bin` (2048 × 512).
- У `REFERENCE_RELOC` вкажіть файл `*_mla_reloc.json` для одного експерта банку INT4. Вентиль і висхідна проєкція використовують блоки по 1024 вхідні канали, а низхідна проєкція — по 512.
- У `KERNEL_DIR` вкажіть вихідний каталог поза робочою копією репозиторію.

```bash
python -m sima_lmm.host.compile_qwen35_experts \
  --expert-dir "$EXPERT_DIR" --reference-reloc "$REFERENCE_RELOC" \
  --output "$KERNEL_DIR"
```

Компілятор перевіряє карту переміщень кожного слота перед записом `prefill8x16.elf`, `decode2.elf` і `decode4.elf`. Скопіюйте каталог на Modalix і вкажіть його шлях на платі в `KERNEL_DIR`. Ці налаштування резервують 16 GiB спільного кешу та попередньо завантажують 10 240 записів. Стежте за перебігом завантаження в стандартному потоці помилок і вимірюйте час запуску окремо.

```bash
unset COUPANG_VISUAL_GRID
unset SIMA_LLIMA_EXPERT_MIN_WEIGHT
export SIMA_LLIMA_EXPERT_GROUPED_DIR="$KERNEL_DIR"
export SIMA_LLIMA_EXPERT_PREFILL_PACK_TOKENS=16
export SIMA_LLIMA_EXPERT_PREFILL_SLOTS=128
export SIMA_LLIMA_EXPERT_SLOTS=8
export SIMA_LLIMA_EXPERT_FUSED=1
export SIMA_LLIMA_EXPERT_FUSED_GROUP=8
export SIMA_LLIMA_BATCHED_DISPATCH=0
export SIMA_LLIMA_EXPERT_SHARED_CACHE_BYTES=17179869184
export SIMA_LLIMA_EXPERT_PRELOAD_ALL=1
export SIMA_LLIMA_EXPERT_BUFFERED_IO=1
export SIMA_LLIMA_EXPERT_LOAD_PROGRESS=1
export SIMA_LLIMA_EXPERT_DECODE_POLICY=full
llima run "$MODEL_DIR" --image_token_merge 0.25
```

Під час попереднього заповнення кожна група містить вісім завдань по 16 рядків. Усі вибрані експерти беруть участь у обчисленні, але порядок додавання у BF16 може змінитися. Порівнюйте відповіді з однаковою часткою об’єднання токенів і тим самим запитом.

За замовчуванням декодування використовує всіх вісьмох експертів (`full`). Щоб перевірити наближене декодування, задайте `SIMA_LLIMA_EXPERT_DECODE_POLICY=4-2-4` і перезапустіть модель. На шарах 0–3 і 32–39 залишаються чотири найкращі експерти, а на шарах 4–31 — два. Кожну збережену вагу система ділить на суму збережених ваг у степені 0,65. Це може змінити відповіді. Щоб відновити початковий спосіб виконання, скасуйте налаштування `SIMA_LLIMA_EXPERT_GROUPED_DIR` і `SIMA_LLIMA_EXPERT_DECODE_POLICY`.
