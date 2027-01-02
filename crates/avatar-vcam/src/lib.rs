//! Virtual camera output.
//!
//! On Windows this fills the OBS Virtual Camera shared-memory queue
//! (`OBSVirtualCamVideo`), matching OBS Studio's
//! `plugins/win-dshow/shared-memory-queue.c`. On macOS it writes frames into
//! the sink stream of the OBS camera extension. On Linux it writes frames to a
//! v4l2loopback device, which other apps open as a normal camera.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VcamError {
    #[cfg_attr(
        target_os = "linux",
        error(
            "virtual camera is not available (load v4l2loopback: sudo modprobe v4l2loopback devices=1 exclusive_caps=1 card_label=\"Avatar Cam\")"
        )
    )]
    #[cfg_attr(
        not(target_os = "linux"),
        error("OBS Virtual Camera is not installed")
    )]
    NotInstalled,
    #[error("OBS Virtual Camera is already in use by another process")]
    AlreadyInUse,
    #[error("invalid frame size: expected {expected} bytes, got {actual}")]
    FrameSize { expected: usize, actual: usize },
    #[error("invalid dimensions {0}x{1}: width and height must be even and non-zero")]
    InvalidDimensions(u32, u32),
    #[error("virtual camera error: {0}")]
    SharedMemory(String),
}

/// Convert RGBA8 pixels to NV12 (BT.601 limited range, 2x2 chroma subsampling).
pub fn rgba_to_nv12(rgba: &[u8], width: u32, height: u32, out: &mut Vec<u8>) {
    let w = width as usize;
    let h = height as usize;
    let y_size = w * h;
    out.clear();
    out.resize(y_size + y_size / 2, 0);

    // Luma plane.
    for y in 0..h {
        let row = y * w * 4;
        let y_row = y * w;
        for x in 0..w {
            let p = row + x * 4;
            let (r, g, b) = (rgba[p] as i32, rgba[p + 1] as i32, rgba[p + 2] as i32);
            let luma = ((66 * r + 129 * g + 25 * b + 128) >> 8) + 16;
            out[y_row + x] = luma.clamp(0, 255) as u8;
        }
    }

    // Chroma planes (interleaved U, V), one sample per 2x2 block.
    let uv_base = y_size;
    let cw = w / 2;
    for cy in 0..h / 2 {
        for cx in 0..cw {
            let mut r = 0i32;
            let mut g = 0i32;
            let mut b = 0i32;
            for dy in 0..2 {
                for dx in 0..2 {
                    let p = ((cy * 2 + dy) * w + (cx * 2 + dx)) * 4;
                    r += rgba[p] as i32;
                    g += rgba[p + 1] as i32;
                    b += rgba[p + 2] as i32;
                }
            }
            r >>= 2;
            g >>= 2;
            b >>= 2;
            let u = ((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128;
            let v = ((112 * r - 94 * g - 18 * b + 128) >> 8) + 128;
            let idx = uv_base + (cy * cw + cx) * 2;
            out[idx] = u.clamp(0, 255) as u8;
            out[idx + 1] = v.clamp(0, 255) as u8;
        }
    }
}

/// Expected NV12 byte length for the given dimensions.
pub fn nv12_len(width: u32, height: u32) -> usize {
    let y = width as usize * height as usize;
    y + y / 2
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::ffi::c_void;
    use std::ptr;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MapViewOfFile, OpenFileMappingW, PAGE_READWRITE,
        UnmapViewOfFile,
    };
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter, QueryPerformanceFrequency,
    };

    const QUEUE_NAME: &str = "OBSVirtualCamVideo";
    const FRAME_HEADER_SIZE: usize = 32;
    const STATE_STARTING: u32 = 1;
    const STATE_READY: u32 = 2;
    const STATE_STOPPING: u32 = 3;

    #[repr(C)]
    struct QueueHeader {
        write_idx: u32,
        read_idx: u32,
        state: u32,
        offsets: [u32; 3],
        queue_type: u32,
        cx: u32,
        cy: u32,
        interval: u64,
        reserved: [u32; 8],
    }

    const _: () = assert!(std::mem::size_of::<QueueHeader>() == 80);

    fn align32(size: usize) -> usize {
        (size + 31) & !31
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// A writer for the OBS Virtual Camera queue.
    pub struct VirtualCamera {
        width: u32,
        height: u32,
        mapping: HANDLE,
        base: *mut u8,
        header: *mut QueueHeader,
        frame_ts: [*mut u64; 3],
        frame_data: [*mut u8; 3],
        nv12: Vec<u8>,
        qpc_freq: i64,
        closed: bool,
    }

    unsafe impl Send for VirtualCamera {}

    impl VirtualCamera {
        /// Create the shared mapping. Fails with `AlreadyInUse` if another
        /// process (for example OBS Studio) already owns the virtual camera.
        pub fn new(width: u32, height: u32, fps: f32) -> Result<Self, VcamError> {
            if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
                return Err(VcamError::InvalidDimensions(width, height));
            }
            let name = wide(QUEUE_NAME);
            unsafe {
                let existing = OpenFileMappingW(0x0004 /* FILE_MAP_READ */, 0, name.as_ptr());
                if !existing.is_null() {
                    CloseHandle(existing);
                    return Err(VcamError::AlreadyInUse);
                }
            }

            let frame_size = width as usize * height as usize * 3 / 2;
            let mut size = align32(std::mem::size_of::<QueueHeader>());
            let mut offsets = [0u32; 3];
            for (i, off) in offsets.iter_mut().enumerate() {
                *off = size as u32;
                size = align32(size + FRAME_HEADER_SIZE + frame_size);
                let _ = i;
            }
            let mapping_size = u32::try_from(size)
                .map_err(|_| VcamError::InvalidDimensions(width, height))?;

            let mapping = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    ptr::null(),
                    PAGE_READWRITE,
                    0,
                    mapping_size,
                    name.as_ptr(),
                )
            };
            if mapping.is_null() {
                let err = unsafe { GetLastError() };
                return Err(VcamError::SharedMemory(format!(
                    "CreateFileMappingW failed (error {err})"
                )));
            }

            let view = unsafe { MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0) };
            if view.Value.is_null() {
                unsafe { CloseHandle(mapping) };
                return Err(VcamError::SharedMemory("MapViewOfFile failed".into()));
            }
            let base = view.Value as *mut u8;
            let header = base as *mut QueueHeader;
            let interval = (10_000_000.0 / fps.max(1.0)) as u64;

            let mut frame_ts = [ptr::null_mut(); 3];
            let mut frame_data = [ptr::null_mut(); 3];
            unsafe {
                ptr::write(
                    header,
                    QueueHeader {
                        write_idx: 0,
                        read_idx: 0,
                        state: STATE_STARTING,
                        offsets,
                        queue_type: 0,
                        cx: width,
                        cy: height,
                        interval,
                        reserved: [0; 8],
                    },
                );
                for i in 0..3 {
                    let off = offsets[i] as usize;
                    frame_ts[i] = base.add(off) as *mut u64;
                    frame_data[i] = base.add(off + FRAME_HEADER_SIZE);
                }
            }

            let mut qpc_freq = 0i64;
            unsafe { QueryPerformanceFrequency(&mut qpc_freq) };

            Ok(Self {
                width,
                height,
                mapping,
                base,
                header,
                frame_ts,
                frame_data,
                nv12: vec![0u8; nv12_len(width, height)],
                qpc_freq,
                closed: false,
            })
        }

        pub fn width(&self) -> u32 {
            self.width
        }

        pub fn height(&self) -> u32 {
            self.height
        }

        /// Current timestamp in 100-ns units (monotonic QPC clock).
        pub fn timestamp_100ns(&self) -> u64 {
            let mut counter = 0i64;
            unsafe { QueryPerformanceCounter(&mut counter) };
            if self.qpc_freq > 0 {
                ((counter as u128 * 10_000_000) / self.qpc_freq as u128) as u64
            } else {
                0
            }
        }

        /// Convert RGBA8 pixels to NV12 and publish one frame.
        pub fn send_rgba(&mut self, rgba: &[u8]) -> Result<(), VcamError> {
            let expected = self.width as usize * self.height as usize * 4;
            if rgba.len() != expected {
                return Err(VcamError::FrameSize {
                    expected,
                    actual: rgba.len(),
                });
            }
            let mut nv12 = std::mem::take(&mut self.nv12);
            rgba_to_nv12(rgba, self.width, self.height, &mut nv12);
            let res = self.send_nv12(&nv12);
            self.nv12 = nv12;
            res
        }

        /// Publish one NV12 frame with the current timestamp.
        pub fn send_nv12(&mut self, frame: &[u8]) -> Result<(), VcamError> {
            let ts = self.timestamp_100ns();
            self.send_nv12_at(frame, ts)
        }

        /// Publish one NV12 frame with an explicit 100-ns timestamp.
        pub fn send_nv12_at(&mut self, frame: &[u8], timestamp: u64) -> Result<(), VcamError> {
            if self.closed {
                return Err(VcamError::SharedMemory("virtual camera is closed".into()));
            }
            let expected = nv12_len(self.width, self.height);
            if frame.len() != expected {
                return Err(VcamError::FrameSize {
                    expected,
                    actual: frame.len(),
                });
            }
            unsafe {
                let h = &mut *self.header;
                h.write_idx = h.write_idx.wrapping_add(1);
                let inc = h.write_idx;
                let idx = (inc % 3) as usize;
                *self.frame_ts[idx] = timestamp;
                ptr::copy_nonoverlapping(frame.as_ptr(), self.frame_data[idx], frame.len());
                h.read_idx = inc;
                h.state = STATE_READY;
            }
            Ok(())
        }

        /// Read back the queue header `(write_idx, read_idx, state, width, height)`.
        pub fn debug_state(&self) -> (u32, u32, u32, u32, u32) {
            unsafe {
                let h = &*self.header;
                (h.write_idx, h.read_idx, h.state, h.cx, h.cy)
            }
        }

        /// Stop the queue and release the mapping.
        pub fn close(&mut self) {
            if self.closed {
                return;
            }
            self.closed = true;
            unsafe {
                if !self.header.is_null() {
                    (*self.header).state = STATE_STOPPING;
                    UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: self.base as *mut c_void,
                    });
                    self.header = ptr::null_mut();
                    self.base = ptr::null_mut();
                }
                if !self.mapping.is_null() {
                    CloseHandle(self.mapping);
                    self.mapping = ptr::null_mut();
                }
            }
        }
    }

    impl Drop for VirtualCamera {
        fn drop(&mut self) {
            self.close();
        }
    }

    /// True when the OBS Virtual Camera DirectShow filter is registered.
    pub fn obs_installed() -> bool {
        use windows_sys::Win32::System::Registry::{
            HKEY_CLASSES_ROOT, KEY_READ, RegCloseKey, RegOpenKeyExW,
        };
        let path = wide("CLSID\\{A3FCE0F5-3493-419F-958A-ABA1250EC20B}");
        let mut key: HANDLE = ptr::null_mut();
        let status = unsafe { RegOpenKeyExW(HKEY_CLASSES_ROOT, path.as_ptr(), 0, KEY_READ, &mut key) };
        if status == 0 {
            unsafe { RegCloseKey(key) };
            true
        } else {
            false
        }
    }
}

#[cfg(windows)]
pub use win::{VirtualCamera, obs_installed};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "linux")]
pub use linux::{VirtualCamera, device_path, obs_installed};

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub use macos::{VirtualCamera, obs_installed};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nv12_conversion_has_expected_planes() {
        let (w, h) = (4u32, 2u32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        // Left half white, right half black.
        for y in 0..h {
            for x in 0..w {
                let p = ((y * w + x) * 4) as usize;
                let v = if x < 2 { 255 } else { 0 };
                rgba[p] = v;
                rgba[p + 1] = v;
                rgba[p + 2] = v;
                rgba[p + 3] = 255;
            }
        }
        let mut nv12 = Vec::new();
        rgba_to_nv12(&rgba, w, h, &mut nv12);
        assert_eq!(nv12.len(), nv12_len(w, h));
        // White luma ~235, black luma ~16.
        assert!((nv12[0] as i32 - 235).abs() <= 1, "white y={}", nv12[0]);
        assert!((nv12[2] as i32 - 16).abs() <= 1, "black y={}", nv12[2]);
        // Chroma for white/black is neutral 128.
        assert!((nv12[8] as i32 - 128).abs() <= 1);
        assert!((nv12[9] as i32 - 128).abs() <= 1);
    }

    #[test]
    fn nv12_red_has_high_v() {
        let rgba = [255u8, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255];
        let mut nv12 = Vec::new();
        rgba_to_nv12(&rgba, 2, 2, &mut nv12);
        assert!(nv12[4] < 100, "U for red should be low, got {}", nv12[4]);
        assert!(nv12[5] > 200, "V for red should be high, got {}", nv12[5]);
    }
}
