//! Virtual camera writer for Linux (v4l2loopback).
//!
//! Frames are written to a v4l2loopback device, which shows up as a normal
//! camera in browsers, Discord, Zoom and OBS. Load the module once:
//!
//! ```text
//! sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label="Avatar Cam"
//! ```
//!
//! `AVATAR_CAM_VCAM` overrides the device path (`/dev/video10`).

use super::*;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};

const V4L2_CAP_VIDEO_OUTPUT: u32 = 0x0000_0002;
const V4L2_CAP_DEVICE_CAPS: u32 = 0x8000_0000;
const V4L2_BUF_TYPE_VIDEO_OUTPUT: u32 = 2;
const V4L2_FIELD_NONE: u32 = 1;
const V4L2_PIX_FMT_YUYV: u32 = fourcc(b'Y', b'U', b'Y', b'V');
const V4L2_PIX_FMT_RGB24: u32 = fourcc(b'R', b'G', b'B', b'3');

const fn fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

const fn ioc(dir: u32, nr: u32, size: u32) -> libc::Ioctl {
    ((dir << 30) | (size << 16) | ((b'V' as u32) << 8) | nr) as libc::Ioctl
}

const VIDIOC_QUERYCAP: libc::Ioctl = ioc(2, 0, std::mem::size_of::<V4l2Capability>() as u32);
const VIDIOC_S_FMT: libc::Ioctl = ioc(3, 5, std::mem::size_of::<V4l2Format>() as u32);

#[repr(C)]
struct V4l2Capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus_info: [u8; 32],
    version: u32,
    capabilities: u32,
    device_caps: u32,
    reserved: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    priv_: u32,
    flags: u32,
    enc: u32,
    quantization: u32,
    xfer_func: u32,
}

#[repr(C)]
union V4l2FormatData {
    pix: V4l2PixFormat,
    raw: [u8; 200],
}

#[repr(C)]
struct V4l2Format {
    type_: u32,
    _pad: u32,
    fmt: V4l2FormatData,
}

const _: () = assert!(std::mem::size_of::<V4l2Capability>() == 104);
const _: () = assert!(std::mem::size_of::<V4l2Format>() == 208);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PixelFormat {
    Yuyv,
    Rgb24,
}

impl PixelFormat {
    fn fourcc(self) -> u32 {
        match self {
            Self::Yuyv => V4L2_PIX_FMT_YUYV,
            Self::Rgb24 => V4L2_PIX_FMT_RGB24,
        }
    }

    fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Yuyv => 2,
            Self::Rgb24 => 3,
        }
    }
}

/// Path of the virtual camera device, if one is present.
pub fn device_path() -> Option<PathBuf> {
    find_output_device().ok()
}

/// A writer for a v4l2loopback virtual camera.
pub struct VirtualCamera {
    file: File,
    path: PathBuf,
    width: u32,
    height: u32,
    format: PixelFormat,
    frame: Vec<u8>,
    frames: u32,
    closed: bool,
}

impl VirtualCamera {
    /// Open a v4l2loopback device and set the output format.
    pub fn new(width: u32, height: u32, fps: f32) -> Result<Self, VcamError> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(VcamError::InvalidDimensions(width, height));
        }
        let path = find_output_device()?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| {
                if e.kind() == std::io::ErrorKind::PermissionDenied {
                    VcamError::SharedMemory(format!(
                        "cannot open {}: permission denied (add your user to the video group)",
                        path.display()
                    ))
                } else if e.raw_os_error() == Some(libc::EBUSY) {
                    VcamError::AlreadyInUse
                } else {
                    VcamError::SharedMemory(format!("open {}: {e}", path.display()))
                }
            })?;

        let format = set_format(&file, width, height).map_err(|e| {
            VcamError::SharedMemory(format!("set format on {}: {e}", path.display()))
        })?;
        let _ = fps;

        let frame_len = (width * height * format.bytes_per_pixel()) as usize;
        log::info!(
            "virtual camera {} {}x{} {:?}",
            path.display(),
            width,
            height,
            format
        );
        Ok(Self {
            file,
            path,
            width,
            height,
            format,
            frame: vec![0u8; frame_len],
            frames: 0,
            closed: false,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Frame counter, kept for the same debug command as the Windows queue.
    pub fn timestamp_100ns(&self) -> u64 {
        self.frames as u64
    }

    /// Convert RGBA8 pixels and publish one frame.
    pub fn send_rgba(&mut self, rgba: &[u8]) -> Result<(), VcamError> {
        let expected = self.width as usize * self.height as usize * 4;
        if rgba.len() != expected {
            return Err(VcamError::FrameSize {
                expected,
                actual: rgba.len(),
            });
        }
        if self.closed {
            return Err(VcamError::SharedMemory("virtual camera is closed".into()));
        }
        match self.format {
            PixelFormat::Yuyv => rgba_to_yuyv(rgba, self.width, self.height, &mut self.frame),
            PixelFormat::Rgb24 => rgba_to_rgb24(rgba, &mut self.frame),
        }
        self.file.write_all(&self.frame).map_err(|e| {
            VcamError::SharedMemory(format!("write {}: {e}", self.path.display()))
        })?;
        self.frames = self.frames.wrapping_add(1);
        Ok(())
    }

    /// Publish one NV12 frame after converting it to the device format.
    pub fn send_nv12(&mut self, frame: &[u8]) -> Result<(), VcamError> {
        let expected = nv12_len(self.width, self.height);
        if frame.len() != expected {
            return Err(VcamError::FrameSize {
                expected,
                actual: frame.len(),
            });
        }
        let mut rgba = vec![0u8; self.width as usize * self.height as usize * 4];
        nv12_to_rgba(frame, self.width, self.height, &mut rgba);
        self.send_rgba(&rgba)
    }

    pub fn send_nv12_at(&mut self, frame: &[u8], _timestamp: u64) -> Result<(), VcamError> {
        self.send_nv12(frame)
    }

    /// `(frames, 0, running, width, height)`.
    pub fn debug_state(&self) -> (u32, u32, u32, u32, u32) {
        (
            self.frames,
            0,
            if self.closed { 3 } else { 2 },
            self.width,
            self.height,
        )
    }

    /// Close the device so readers see the camera go idle.
    pub fn close(&mut self) {
        self.closed = true;
    }
}

impl Drop for VirtualCamera {
    fn drop(&mut self) {
        self.close();
    }
}

/// True when a v4l2loopback output device is available.
pub fn obs_installed() -> bool {
    find_output_device().is_ok()
}

fn find_output_device() -> Result<PathBuf, VcamError> {
    if let Ok(path) = std::env::var("AVATAR_CAM_VCAM") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Ok(path);
        }
        return Err(VcamError::SharedMemory(format!(
            "AVATAR_CAM_VCAM={} does not exist",
            path.display()
        )));
    }

    let mut candidates = Vec::new();
    let entries = std::fs::read_dir("/sys/class/video4linux").map_err(|_| VcamError::NotInstalled)?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("video") {
            continue;
        }
        let path = PathBuf::from("/dev").join(name.as_ref());
        if let Some(info) = probe_device(&path) {
            if info.output {
                candidates.push((score(&info), path, info));
            }
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    candidates
        .into_iter()
        .next()
        .map(|(_, path, _)| path)
        .ok_or(VcamError::NotInstalled)
}

struct DeviceInfo {
    driver: String,
    card: String,
    output: bool,
}

fn probe_device(path: &Path) -> Option<DeviceInfo> {
    let file = OpenOptions::new().read(true).write(true).open(path).ok()?;
    let mut cap = V4l2Capability {
        driver: [0; 16],
        card: [0; 32],
        bus_info: [0; 32],
        version: 0,
        capabilities: 0,
        device_caps: 0,
        reserved: [0; 3],
    };
    let rc = unsafe { libc::ioctl(file.as_raw_fd(), VIDIOC_QUERYCAP, &mut cap) };
    if rc != 0 {
        return None;
    }
    let caps = if cap.capabilities & V4L2_CAP_DEVICE_CAPS != 0 {
        cap.device_caps
    } else {
        cap.capabilities
    };
    Some(DeviceInfo {
        driver: cstr(&cap.driver),
        card: cstr(&cap.card),
        output: caps & V4L2_CAP_VIDEO_OUTPUT != 0,
    })
}

fn score(info: &DeviceInfo) -> u8 {
    let card = info.card.to_ascii_lowercase();
    let driver = info.driver.to_ascii_lowercase();
    if card.contains("avatar cam") {
        4
    } else if card.contains("obs") {
        3
    } else if driver.contains("v4l2 loopback") || driver.contains("v4l2loopback") {
        2
    } else if card.contains("loopback") || card.contains("dummy") {
        1
    } else {
        0
    }
}

fn set_format(file: &File, width: u32, height: u32) -> std::io::Result<PixelFormat> {
    for format in [PixelFormat::Yuyv, PixelFormat::Rgb24] {
        let mut fmt = V4l2Format {
            type_: V4L2_BUF_TYPE_VIDEO_OUTPUT,
            _pad: 0,
            fmt: V4l2FormatData { raw: [0; 200] },
        };
        fmt.fmt.pix = V4l2PixFormat {
            width,
            height,
            pixelformat: format.fourcc(),
            field: V4L2_FIELD_NONE,
            bytesperline: width * format.bytes_per_pixel(),
            sizeimage: width * height * format.bytes_per_pixel(),
            colorspace: 0,
            priv_: 0,
            flags: 0,
            enc: 0,
            quantization: 0,
            xfer_func: 0,
        };
        let rc = unsafe { libc::ioctl(file.as_raw_fd(), VIDIOC_S_FMT, &mut fmt) };
        if rc == 0 {
            let got = unsafe { fmt.fmt.pix.pixelformat };
            if got == format.fourcc() {
                return Ok(format);
            }
        }
    }
    Err(std::io::Error::other(
        "device rejected YUYV and RGB24 output formats",
    ))
}

fn cstr(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Convert RGBA8 to packed YUYV (BT.601 limited range).
pub fn rgba_to_yuyv(rgba: &[u8], width: u32, height: u32, out: &mut Vec<u8>) {
    let w = width as usize;
    let h = height as usize;
    out.resize(w * h * 2, 0);
    for y in 0..h {
        for x in (0..w).step_by(2) {
            let p0 = (y * w + x) * 4;
            let p1 = (y * w + x + 1) * 4;
            let (y0, u0, v0) = rgb_to_yuv(rgba[p0], rgba[p0 + 1], rgba[p0 + 2]);
            let (y1, u1, v1) = rgb_to_yuv(rgba[p1], rgba[p1 + 1], rgba[p1 + 2]);
            let i = (y * w + x) * 2;
            out[i] = y0;
            out[i + 1] = ((u0 as u16 + u1 as u16) / 2) as u8;
            out[i + 2] = y1;
            out[i + 3] = ((v0 as u16 + v1 as u16) / 2) as u8;
        }
    }
}

fn rgba_to_rgb24(rgba: &[u8], out: &mut Vec<u8>) {
    out.resize(rgba.len() / 4 * 3, 0);
    for (src, dst) in rgba.chunks_exact(4).zip(out.chunks_exact_mut(3)) {
        dst[0] = src[0];
        dst[1] = src[1];
        dst[2] = src[2];
    }
}

fn rgb_to_yuv(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let (r, g, b) = (r as i32, g as i32, b as i32);
    let y = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
    let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
    let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
    (
        y.clamp(0, 255) as u8,
        u.clamp(0, 255) as u8,
        v.clamp(0, 255) as u8,
    )
}

fn nv12_to_rgba(nv12: &[u8], width: u32, height: u32, rgba: &mut [u8]) {
    let w = width as usize;
    let h = height as usize;
    let y_plane = &nv12[..w * h];
    let uv = &nv12[w * h..];
    for y in 0..h {
        for x in 0..w {
            let yy = y_plane[y * w + x] as i32;
            let uv_i = (y / 2) * w + (x & !1);
            let u = uv[uv_i] as i32;
            let v = uv[uv_i + 1] as i32;
            let c = yy - 16;
            let d = u - 128;
            let e = v - 128;
            let r = (298 * c + 409 * e + 128) >> 8;
            let g = (298 * c - 100 * d - 208 * e + 128) >> 8;
            let b = (298 * c + 516 * d + 128) >> 8;
            let p = (y * w + x) * 4;
            rgba[p] = r.clamp(0, 255) as u8;
            rgba[p + 1] = g.clamp(0, 255) as u8;
            rgba[p + 2] = b.clamp(0, 255) as u8;
            rgba[p + 3] = 255;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuyv_has_two_bytes_per_pixel() {
        let rgba = [255u8, 0, 0, 255, 255, 0, 0, 255];
        let mut yuyv = Vec::new();
        rgba_to_yuyv(&rgba, 2, 1, &mut yuyv);
        assert_eq!(yuyv.len(), 4);
        assert!(yuyv[3] > 200, "V for red should be high, got {}", yuyv[3]);
    }
}
