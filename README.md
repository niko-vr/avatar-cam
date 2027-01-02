# Avatar Cam

[Русская версия](README.ru.md)

![Niko, Expie and TWM in Avatar Cam](docs/cover.png)

Avatar Cam replaces your webcam picture with a 3D or 2D avatar that copies you. It tracks you through an ordinary webcam and sends the result to **OBS Virtual Camera**, so it can be picked as a camera in apps that support one.

Windows, macOS (Apple Silicon), and Linux. Written in Rust, runs on the CPU, and all tracking happens on your machine.

![The Avatar Cam window](docs/window.png)

## What it tracks

- **Face:** 478 points and 52 expression values: blinking, gaze, brows, smile, mouth.
- **Head and body:** head rotation, torso turn and lean, and your position in the frame, including closer and further.
- **Arms:** shoulders, elbows and wrists with depth. An arm that leaves the frame lowers smoothly.
- **Hands:** 21 points per hand. Wrists turn on VRM avatars; fingers curl if the model has finger bones.
- **Voice:** rough lip sync from the microphone, five vowels.

## Avatars

- **3D:** VRM 1.0. The loader also reads VRM 0.x, but that is untested.
- **2D:** layered PNG folders. One avatar, Mika, is included.

Niko, TWM and Expie from the pictures are **not included**. They are made from other people's models and are for personal use only. Add your own `.vrm` in the app window or put it in `assets/avatars/`.

## Download

1. Install [OBS Studio](https://obsproject.com/). It provides the virtual camera and does not have to stay open. On a Mac, open OBS once and allow the camera extension if macOS asks.
2. On Windows, install the [Visual C++ runtime (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) if you don't have it yet.
3. Get the zip from [Releases](https://github.com/niko-vr/avatar-cam/releases), unpack the whole folder and run `avatar-cam.exe` on Windows, or `Avatar Cam.app` on a Mac. Keep `assets` next to the program.

The Windows exe is not signed, so Windows may show a SmartScreen warning on the first start. The Mac build is for Apple Silicon and macOS 13 or later.

### Linux

1. Install the v4l2loopback kernel module (`v4l2loopback-dkms` on Debian/Ubuntu, `v4l2loopback-dkms` or `v4l2loopback` on other distros).
2. Load a virtual camera once (or after each reboot):

```bash
sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="Avatar Cam"
```

3. Get the Linux archive, unpack the whole folder and run `./avatar-cam`. Keep `assets` next to the binary. The archive already contains the ONNX Runtime library.

Your user must be able to open `/dev/video*` (usually the `video` group). In a call app, pick the camera named **Avatar Cam**.

## Use

1. Pick an avatar or add your own `.vrm`.
2. Press **Start avatar** and look straight at the camera for two seconds with a calm face.
3. Choose **OBS Virtual Camera** on Windows and Mac, or **Avatar Cam** on Linux, in your call app. Open Avatar Cam first, then turn the video on.

The interface is in English and Russian. It follows the system language, and the button at the top switches it. On a Mac, allow camera and microphone access when the system asks.

## Build from source

You need Rust. On Windows and Mac you also need OBS Studio; `windres` is optional and only adds the icon to the exe. On Linux install the development packages for ALSA, V4L2, GTK 3 and Vulkan.

```powershell
git clone https://github.com/niko-vr/avatar-cam
cd avatar-cam
cargo build --release -p avatar-app
.\target\release\avatar-cam.exe
```

On a Mac:

```sh
git clone https://github.com/niko-vr/avatar-cam
cd avatar-cam
cargo build --release -p avatar-app
./target/release/avatar-cam
```

`macos/bundle.sh` builds `Avatar Cam.app` with the assets inside the bundle.

On Linux, `linux/package.sh` builds `target/release/avatar-cam-<version>-linux-x86_64.tar.gz` with the binary and `assets`.

## Known limits

- Your face has to be fairly close to the camera, as when sitting at a desk.
- Fast hand swings blur, and the fingers hold their last position until the hand is clear again.
- Hands pressed together can overlap on the avatar.
- No hair or cloth physics yet.

## Licences

The code is MIT, see [LICENSE](LICENSE). The tracking models are Google MediaPipe models converted to ONNX, under Apache-2.0. ONNX Runtime is MIT.

Face tracking is ported from [VRC-Openface](https://github.com/setsumi-vrc/VRC-Openface) (MIT), and head rotation from [lightweight-cpu-vtuber-tracker](https://github.com/GPA-N/lightweight-cpu-vtuber-tracker) (MIT). The interface uses shadcn-egui (MIT). Licence texts are in `licenses/`.

Model authors: Niko and TWM by pungsun3497, Expie by Akittu.
