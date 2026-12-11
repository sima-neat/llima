# Робототехнічні політики (VLA)

LLiMa компілює робототехнічні політики vision-language-action (VLA) для Modalix. Політика
приймає зображення з камер, стан робота та інструкцію, наприклад «pick up the
cube», і повертає фрагмент дій, які має виконати робот.

1. [Скомпілюйте політику](#compile-a-policy) з її контрольної точки.
2. [Розгорніть](deployment.md) вихідний каталог на DevKit, як і будь-яку модель LLiMa.
3. [Запустіть її](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)
   зі свого застосунку на C++ або Python за допомогою Neat; навчальний посібник
   [Run a Robot Policy](/tutorials/run-a-robot-policy) крок за кроком розбирає один запит.

## Підтримувані політики

| Політика | Контрольна точка | Камери | Кроки знешумлення | Дій на запит | Ваги | Час на запит | Точність (косинус / середня похибка) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA | LeRobot `type: smolvla`, донавчена на LIBERO | 2 × 256 × 256 | 10 | 50 × 7 | INT8 ([конфігурація шарів](quantizing_vla.md#choosing-precisions-with-a-configuration-file), перший приклад) | 134.9 ms | 0.9995 / 0.0213 |
| π0.5 | LeRobot `type: pi05`, донавчена на LIBERO | 2 × 256 × 256 | 10 | 50 × 7 | INT8 ([конфігурація шарів](quantizing_vla.md#choosing-precisions-with-a-configuration-file), перший приклад) | близько 309 ms | 0.9969 / 0.0157 |
| GR00T N1.6 | Isaac-GR00T `Gr00tN1d6`, RoboCasa | 3 × 256 × 256 | 4 | 16 × 12 | INT8, блоки DiT в INT4 ([конфігурація шарів](quantizing_vla.md#choosing-precisions-with-a-configuration-file), приклад для GR00T) | 227.8 ms | 0.9986 / 0.0124 |
| GR00T N1.7 | Isaac-GR00T `Gr00tN1d7`, донавчена на SO-101 | 2 × 480 × 640 | 4 | 16 × 6 | INT8, блоки DiT в INT4 ([конфігурація шарів](quantizing_vla.md#choosing-precisions-with-a-configuration-file), приклад для GR00T) | 188.1 ms | 0.9980 / 0.0095 |

Виміряно на Modalix DevKit, випуск платформи 3.0.0. Стовпець «Камери» вказує кількість
камер і розмір кадру (висота × ширина), що надсилається в кожному запиті. Час на запит —
це медіанний час від надходження кадрів камер до отримання дій, включно з попередньою обробкою камер.

Точність порівнює дії DevKit з політикою з рухомою комою на восьми
запитах, записаних із набору даних політики: середня косинусна подібність (1 — це
повний збіг) і середня абсолютна похибка, обидві в нормалізованих одиницях дій політики.
Збірка з вагами INT8 або INT4 у будь-якому графі проходить при косинусі 0.995 або більше та
похибці 0.03 або менше; для збірки, усі графи якої лишаються BF16, поріг — 0.999 і 0.01.

## Компіляція політики

Компілюйте з локального каталогу контрольної точки. LLiMa розпізнає сімейство політики за
`config.json` контрольної точки, тож команда однакова для всіх сімейств:

``` console
llima-compile -c layers.py -o pi05_out ./pi05_checkpoint --data ./libero_dataset
```

- `-c layers.py` обирає точність для кожної частини політики; див.
  [Quantizing a VLA for LLiMa](quantizing_vla.md). Без нього всі графи — BF16.
- `--data` вказує на набір даних LeRobot, на якому навчали політику. LLiMa записує
  вісім записаних запитів (фікстур) з очікуваними діями, які використовуються для перевірки
  збірки. `--num_fixtures` змінює їхню кількість.

Для SmolVLA потрібні ще дві речі:

- донавчена політика, файли процесора LeRobot якої містять статистику `observation.state` і
  `action`. Контрольна точка попереднього навчання `lerobot/smolvla_base` її не має і
  відхиляється;
- конфігурація та токенізатор основи SmolVLM у локальному кеші Hugging Face
  під іменем `vlm_model_name` контрольної точки. Завантажте їх один раз:

``` console
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct config.json tokenizer.json tokenizer_config.json special_tokens_map.json added_tokens.json vocab.json merges.txt
```

Контрольні точки GR00T (Isaac-GR00T) компілюються тією самою командою. Дві відмінності:

- Перетворення зображення зберігає співвідношення сторін камери, тож розмір скомпільованого
  зображення залежить від розміру вашої камери: передайте `--data` або задайте `camera_size=(height, width)` в
  `ActionCompileOptions`.
- Для контрольної точки з відносними діями передайте `--data`: він записує назви дій набору
  даних у файли процесора політики, які потрібні для розгортання (rollout) у LeRobot.

Рекомендований вибір — ваги INT4 у блоках DiT; див. приклад для GR00T у
[Quantizing a VLA for LLiMa](quantizing_vla.md#choosing-precisions-with-a-configuration-file).

Ширина префікса, контекст і кеш K/V визначаються контрольною точкою, тому
`--max_num_tokens`, `--language_group_size`, `--future_token_mask_size` та
`--quantize_kv_cache` не застосовуються. Таблиця вкладень токенів лишається BF16, якщо не задано
`--quantize_embeddings`.

Вихідний каталог містить скомпільовані графи, конфігурацію LeRobot політики
та файли процесора, а також фікстури.

Політика приймає інструкції такої довжини, з якою її навчали. Щоб пришвидшити кожен
запит, скомпілюйте її для меншої кількості токенів інструкції за допомогою `max_instruction_tokens`; див.
[Моделі дій (VLA)](compilation_genai.md#action-models-vla) у посібнику з компіляції.

## Що очікує скомпільована політика

`devkit/policy_contract.json` у каталозі моделі описує запит. Вам потрібні
наведені нижче поля; решта файлу призначена для середовища виконання.

``` json
{
  "cameras": [
    {"key": "observation.images.image", "order": 0, "source_height": 256, "source_width": 256, "optional": true},
    {"key": "observation.images.image2", "order": 1, "source_height": 256, "source_width": 256, "optional": true}
  ],
  "state": {"key": "observation.state", "size": 8},
  "actions": {"key": "action", "size": 7, "horizon": 50},
  "robot": {"fps": 10.0}
}
```

- `cameras`: надсилайте один кадр на камеру в порядку `order`. `key` — назва камери в
  навчальному наборі даних. Камеру з `optional` можна не включати в запит.
- `state.size`: кількість значень стану, об'єднаних у порядку `observation.state`
  набору даних.
- `actions.horizon` × `actions.size`: форма фрагмента дій, який повертає запит.
- `robot.fps`: частота керування, з якою навчали політику.

## Камери

Надсилайте кожен кадр камери таким, яким він надходить із камери, у форматі RGB `uint8`. Політика змінює розмір,
доповнює, обрізає та нормалізує його точно так, як під час навчання, тож не змінюйте розмір і не нормалізуйте
кадри самостійно.

- π0.5 і SmolVLA приймають кадри будь-якого розміру: вони змінюють розмір із доповненням.
- GR00T обрізає та змінює розмір для одного розміру кадру, `source_height` × `source_width` у
  контракті, заданого під час компіляції політики. Кадр іншого розміру відхиляється з повідомленням
  `Camera <key> frames must be <height> x <width> (height x width), got <height> x <width>`.

## Можливі помилки

| Повідомлення | Причина | Що робити |
| --- | --- | --- |
| `<checkpoint> has no config.json` | Каталог не є збереженою політикою. | Вкажіть `llima-compile` каталог, у який LeRobot зберіг політику. |
| `<checkpoint> has no <file>; LeRobot saves it with the policy` | Бракує файлів процесора або статистики. | Скопіюйте весь каталог політики, а не лише ваги. |
| `Unknown action-model family '<name>'; known: ...` | Тип політики контрольної точки не підтримується. | Використовуйте одну з наведених вище політик. |
| `The SmolVLA backbone <repository> is not in the local Hugging Face cache; ...` | Файли основи SmolVLM не завантажено. | Виконайте команду `hf download`, яку виводить повідомлення. |
| `<dir> is not a LeRobot dataset (no meta/info.json)` | `--data` не вказує на набір даних LeRobot. | Передайте кореневий каталог набору даних. |
| `resume would change the package written from other inputs: ...` | `--resume` передано з іншими параметрами, файлами контрольної точки або версіями інструментів, ніж у збірки, яку він продовжує. | Передайте ті самі або зберіть заново без `--resume`. |
| `... the group size must divide the input channels` | Попередньо квантована контрольна точка використовує розмір групи, який LLiMa не може прочитати. | Квантуйте з групами по 128 або 256 вхідних каналів. |

## Наступні кроки

- [Quantizing a VLA for LLiMa](quantizing_vla.md): точності для кожної частини та
  попередньо квантовані контрольні точки.
- [Запуск робототехнічної політики](/develop-apps/development-workflow/genai-model/direct-api#run-a-robot-policy)
  із застосунку на C++ або Python за допомогою Neat.
- [Приклади](https://developer.sima.ai/examples): керування маніпулятором SO-101 за допомогою політики.
