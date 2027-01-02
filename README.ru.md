# Avatar Cam

[English version](README.md)

Аватар вместо веб-камеры: камера следит за лицом, мимикой, головой, руками и голосом, а в **OBS Virtual Camera** уходит готовый кадр с 2D- или 3D-аватаром. В Discord, Telegram, Zoom и браузере выбираешь «OBS Virtual Camera» — собеседник видит аватара, а не тебя.

Написано на чистом Rust (без Electron, Node.js, Python, LiveKit, ZeroTier и Docker). Работает на Windows, macOS (Apple Silicon) и Linux, всё считается локально на CPU.

## Что умеет

- **Трекинг с камеры** (ONNX Runtime, модели MediaPipe):
  - лицо: 478 точек, 52 blendshape (моргание, улыбка, брови, рот и т. д.);
  - поворот головы (yaw / pitch / roll) и взгляд глаз;
  - движение всем телом: аватар сдвигается в кадре вместе с тобой в стороны, вверх-вниз, ближе и дальше, корпус поворачивается и наклоняется за плечами;
  - плечи и руки: 33 точки позы с глубиной (модель BlazePose full); рука, которой не видно в кадре, плавно опускается;
  - кисти: по 21 точке на руку, поворот запястья у всех VRM, сгиб пальцев у моделей с костями пальцев;
  - **липсинк по микрофону**: громкость голоса + грубая оценка гласной (а/и/у/э/о) по формантам.
- **Два типа аватаров**:
  - **3D VRM** (VRM 1.0 и 0.x): скиннинг, морф-таргеты, toon-шейдинг, поворот головы/шеи/глаз, руки по позе, мимика и липсинк;
  - **2D / 2.5D** из слоёв PNG: параллакс и покачивание от наклона головы, слои моргания, формы рта и эмоций.
- **Виртуальная камера**: на Windows пишет NV12-кадры в разделяемую память **OBS Virtual Camera**, на Mac — во входной поток расширения камеры OBS, на Linux — кадры в устройство v4l2loopback. OBS Studio при этом запускать не нужно.
- **Фон**: хромакей (зелёный), любой цвет или картинка.
- **Окно на egui + shadcn-egui**: карточки аватаров, камера, микрофон, фон, одна кнопка запуска. Вывод в камеру идёт отдельным потоком и не зависит от окна: его можно свернуть.

## Скачать

1. Установи [OBS Studio](https://obsproject.com/): из него нужна виртуальная камера, держать OBS открытым не надо. На Mac один раз открой OBS и разреши расширение камеры, если система спросит.
2. На Windows установи [Visual C++ runtime (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe), если его ещё нет.
3. Скачай zip из [Releases](https://github.com/niko-vr/avatar-cam/releases), распакуй папку целиком и запусти `avatar-cam.exe` на Windows или `Avatar Cam.app` на Mac. Папка `assets` должна лежать рядом.

Программа для Windows не подписана, поэтому при первом запуске может появиться предупреждение SmartScreen. Сборка для Mac рассчитана на Apple Silicon и macOS 13 или новее.

### Linux

1. Поставь модуль ядра v4l2loopback (`v4l2loopback-dkms` в Debian/Ubuntu).
2. Один раз загрузи виртуальную камеру (и снова после перезагрузки):

```bash
sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="Avatar Cam"
```

3. Скачай Linux-архив, распакуй папку целиком и запусти `./avatar-cam`. Папка `assets` должна лежать рядом. Библиотека ONNX Runtime уже внутри.

Пользователь должен открывать `/dev/video*` (обычно группа `video`). В программе для звонков выбери камеру **Avatar Cam**.

Интерфейс на русском и английском: язык берётся из системы, переключается кнопкой вверху окна. На Mac при первом запуске разреши доступ к камере и микрофону.

## Сборка из исходников

```powershell
git clone https://github.com/niko-vr/avatar-cam
cd avatar-cam
cargo build --release -p avatar-app
.\target\release\avatar-cam.exe
```

На Mac:

```sh
git clone https://github.com/niko-vr/avatar-cam
cd avatar-cam
cargo build --release -p avatar-app
./target/release/avatar-cam
```

Скрипт `macos/bundle.sh` собирает `Avatar Cam.app` и кладёт `assets` внутрь бандла. На Linux `linux/package.sh` собирает архив с бинарником и `assets`.

В окне:

1. Выбери аватара (или добавь свой `.vrm`).
2. Нажми **«Включить аватара»** и секунды две смотри в камеру прямо, со спокойным лицом: программа запоминает нейтральное положение.
3. В Discord / Telegram / Zoom выбери камеру **OBS Virtual Camera** на Windows и Mac или **Avatar Cam** на Linux. Сначала открой Avatar Cam, потом включай видео: пока программа закрыта, виртуальная камера молчит, и браузер может без предупреждения взять обычную камеру.

Сел иначе — нажми **«Откалибровать»**.

Если камера не открывается или показывает заглушку — проверь, что она не занята другим приложением и разрешена в параметрах конфиденциальности: на Windows это «Конфиденциальность → Камера», на Mac — «Системные настройки → Конфиденциальность и безопасность → Камера».

### Команды для проверки без окна

```powershell
avatar-cam list                       # аватары, камеры, микрофоны, есть ли OBS Virtual Camera
avatar-cam probe-vcam --frames 30     # записать тестовый узор в виртуальную камеру
avatar-cam probe-track clip.rgba 1280 720 --fps 30 --avatar mika --out DIR   # прогнать трекинг по сырому видео RGBA
avatar-cam render avatar.vrm out.png  # отрендерить аватар в PNG
```

## Как это работает

```text
камера ─► последний кадр ─┬─► лицо: 478 точек, мимика, поворот головы   [поток]
                          └─► тело: 33 точки позы                       [поток]
микрофон ─► липсинк (громкость + форманты)
        ▼
  фильтры One Euro, калибровка нейтрали, возврат к покою ─► MotionState
        ▼
  вывод с постоянной частотой (wgpu, без окна)                          [поток]
        ├─► RGBA → виртуальная камера (NV12 на Windows, BGRA на Mac, YUYV на Linux)
        └─► предпросмотр в окне
```

## 3D-аватары не лежат в git

Файлов `.vrm` в репозитории нет: Niko, TWM и Expie сделаны из чужих моделей и только для личного использования. После клонирования трекинг работает сразу, в комплекте есть 2D-аватар Mika, а свой `.vrm` можно добавить в окне программы или положить в `assets/avatars/`.

## Структура

```text
crates/
  avatar-core/        MotionState, фильтры, липсинк, маппинг выражений, конфиг, формат 2D-аватара
  avatar-tracker/     камера (nokhwa: MSMF на Windows, AVFoundation на Mac, V4L2 на Linux), микрофон (cpal), ONNX-пайплайны лица и тела
  avatar-render/      wgpu-рендерер: 2D-слои и VRM (загрузка glTF+VRM, скиннинг, морфы, toon)
  avatar-vcam/        запись кадров: OBS Virtual Camera на Windows и Mac, v4l2loopback на Linux
  avatar-app/         окно (eframe/egui) и CLI
  avatar-assets-gen/  генератор mika, иконки, импорт моделей Source (mdl_import), сборка VRM (vrm_pack)
assets/
  icon.ico / icon.png  иконка приложения (портрет Niko, собирается gen_icon)
  runtime/            onnxruntime.dll, libonnxruntime.dylib и libonnxruntime.so (ONNX Runtime 1.31, MIT)
  models/             ONNX-модели MediaPipe (Apache-2.0)
  avatars/mika/       2D-аватар: avatar.json + 17 PNG-слоёв
  avatars/specs/      JSON-описания для сборки VRM из GLB (vrm_pack)
macos/
  Info.plist          описание бандла и тексты запросов камеры и микрофона
  bundle.sh           сборка Avatar Cam.app
linux/
  package.sh          сборка Linux-архива с бинарником и assets
```

## Аватары

В репозитории есть только Mika, остальные перечислены для справки.

| Аватар | Файл | Что умеет |
|---|---|---|
| Niko (OneShot) | `assets/avatars/niko.vrm` | поворот головы, глаза, моргание, рот (a/i/u/e/o), улыбка, удивление, злость, грусть |
| TWM / The World Machine | `assets/avatars/twm.vrm` | то же, что Niko: голова, глаза, моргание, рот, эмоции; цвета — режим TWM из исходной модели |
| Expie / SAW-01 | `assets/avatars/expie.vrm` | голова, глаза, моргание, рот с зубами, улыбка, злость, грусть, удивление; шарф, жилет, подсумок, бинты |
| Mika (2D) | `assets/avatars/mika/` | параллакс и наклон головы, моргание, формы рта, эмоции |

VRM-аватары собраны из исходных моделей в формате Blender/FBX: чистка скелета, привязка к одной арматуре, масштаб ~1.5–1.7 м, экспорт в GLB и упаковка в VRM 1.0 утилитой `vrm_pack` по спецификации из `assets/avatars/specs/`:

```powershell
vrm_pack model.glb spec.json out.vrm
```

Модель Garry's Mod / Source превращается в GLB без Blender; одежда и набор морфов задаются в той же спецификации:

```powershell
mdl_import model.mdl папка_с_vtf spec.json out.glb
```

## Формат 2D-аватара

Папка с `avatar.json` и PNG-слоями размером с холст (например, 1280×720):

```json
{
  "name": "Mika",
  "size": [1280, 720],
  "head_pivot": [640, 380],
  "layers": [
    {"id": "body", "file": "body.png", "parallax": 0.08, "sway": 0.1},
    {"id": "eyes_open", "file": "eyes_open.png", "parallax": 0.62, "sway": 0.5, "blink": "open"},
    {"id": "eyes_closed", "file": "eyes_closed.png", "parallax": 0.62, "sway": 0.5, "blink": "closed"},
    {"id": "mouth_a", "file": "mouth_a.png", "parallax": 0.62, "sway": 0.5, "mouth": "a"},
    {"id": "emotion_happy", "file": "emotion_happy.png", "parallax": 0.62, "sway": 0.5, "emotion": "happy"}
  ]
}
```

- `parallax` — сдвиг слоя от поворота головы, `sway` — наклон от roll.
- `blink`: `open` / `closed`; `mouth`: `neutral`, `a`, `i`, `u`, `e`, `o`; `emotion`: `happy`, `angry`, `sad`, `surprised`, `relaxed`.

## Ограничения

- У Niko и TWM нет костей пальцев, а кисти спрятаны в рукавах: у них двигаются только руки и запястья.
- При быстром взмахе кисть смазывается в кадре, и пальцы на это время держат последнее положение.
- Лицо должно быть близко к камере (обычная посадка за столом); мелкое лицо вдалеке не находится.
- VRM 0.x поддержан в загрузчике, но проверен только VRM 1.0.
- Нет физики волос/одежды (spring bones) — только скелет и морфы.
- Липсинк по микрофону грубый (5 гласных по формантам), это не точная фонема.
- Виртуальная камера требует установленного OBS Studio (драйвер OBS Virtual Camera).

## Лицензии

- Код проекта — MIT, текст в `LICENSE`.
- ONNX Runtime (© Microsoft) — MIT, текст в `licenses/onnxruntime-MIT.txt`.
- Модели MediaPipe (`assets/models`, © Google) — Apache-2.0, текст в `licenses/MediaPipe-models-Apache-2.0.txt`. Файлы `.onnx` — это модели Google, переведённые из TFLite в ONNX.
- `VRM1_Constraint_Twist_Sample.vrm` — © 2022 pixiv Inc., лицензия VRM 1.0 (разрешено использование и распространение).
- 2D-аватар `mika` сгенерирован скриптом `avatar-assets-gen` и принадлежит проекту.
- Трекинг лица перенесён из [VRC-Openface](https://github.com/setsumi-vrc/VRC-Openface) (MIT), расчёт поворота головы — из [lightweight-cpu-vtuber-tracker](https://github.com/GPA-N/lightweight-cpu-vtuber-tracker) (MIT); тексты в `licenses/`.
- Интерфейс — shadcn-egui (MIT), чтение файлов Source — vformats (MIT / Apache-2.0).
- `expie.vrm` собран из аддона Garry's Mod «Akittu's Stylized Expie» (автор Akittu), только для личного использования.
- `niko.vrm` и `twm.vrm` собраны из модели Niko v6.0.3 (автор pungsun3497), только для личного использования; не для публикации и перепродажи.
