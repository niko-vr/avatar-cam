//! OBS Virtual Camera writer for macOS (CoreMediaIO camera extension).

use super::*;
use std::ffi::{CStr, c_char};
use std::os::raw::c_int;
use std::ptr;

#[repr(C)]
struct AvatarVcam {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn avatar_vcam_installed() -> c_int;
    fn avatar_vcam_open(
        width: u32,
        height: u32,
        fps: f64,
        out: *mut *mut AvatarVcam,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn avatar_vcam_send_rgba(cam: *mut AvatarVcam, rgba: *const u8, len: usize) -> c_int;
    fn avatar_vcam_state(cam: *mut AvatarVcam, frames: *mut u32, width: *mut u32, height: *mut u32);
    fn avatar_vcam_close(cam: *mut AvatarVcam);
}

/// A writer for the OBS Virtual Camera sink stream.
pub struct VirtualCamera {
    raw: *mut AvatarVcam,
    width: u32,
    height: u32,
    closed: bool,
}

unsafe impl Send for VirtualCamera {}

impl VirtualCamera {
    /// Open the OBS camera extension sink. OBS Studio itself does not need to be running.
    pub fn new(width: u32, height: u32, fps: f32) -> Result<Self, VcamError> {
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(VcamError::InvalidDimensions(width, height));
        }
        let mut raw = ptr::null_mut();
        let mut err = [0 as c_char; 256];
        let status = unsafe {
            avatar_vcam_open(width, height, fps as f64, &mut raw, err.as_mut_ptr(), err.len())
        };
        if status != 0 || raw.is_null() {
            let message = unsafe { CStr::from_ptr(err.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            return Err(match status {
                1 => VcamError::NotInstalled,
                _ if message.is_empty() => {
                    VcamError::SharedMemory("OBS Virtual Camera did not start".into())
                }
                _ => VcamError::SharedMemory(message),
            });
        }
        Ok(Self {
            raw,
            width,
            height,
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
        let mut frames = 0u32;
        unsafe { avatar_vcam_state(self.raw, &mut frames, ptr::null_mut(), ptr::null_mut()) };
        frames as u64
    }

    /// Convert RGBA8 pixels to BGRA and publish one frame.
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
        let status = unsafe { avatar_vcam_send_rgba(self.raw, rgba.as_ptr(), rgba.len()) };
        if status != 0 {
            return Err(VcamError::SharedMemory(format!(
                "OBS Virtual Camera rejected a frame ({status})"
            )));
        }
        Ok(())
    }

    /// Publish one NV12 frame. The macOS camera path converts from RGBA, so this is unused.
    pub fn send_nv12(&mut self, frame: &[u8]) -> Result<(), VcamError> {
        let expected = nv12_len(self.width, self.height);
        if frame.len() != expected {
            return Err(VcamError::FrameSize {
                expected,
                actual: frame.len(),
            });
        }
        Err(VcamError::SharedMemory(
            "NV12 frames are not sent on macOS".into(),
        ))
    }

    pub fn send_nv12_at(&mut self, frame: &[u8], _timestamp: u64) -> Result<(), VcamError> {
        self.send_nv12(frame)
    }

    /// `(frames, 0, running, width, height)`.
    pub fn debug_state(&self) -> (u32, u32, u32, u32, u32) {
        let mut frames = 0u32;
        let mut width = 0u32;
        let mut height = 0u32;
        unsafe { avatar_vcam_state(self.raw, &mut frames, &mut width, &mut height) };
        (frames, 0, if self.closed { 3 } else { 2 }, width, height)
    }

    /// Stop the sink stream and release the camera.
    pub fn close(&mut self) {
        if self.closed {
            return;
        }
        self.closed = true;
        if !self.raw.is_null() {
            unsafe { avatar_vcam_close(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

impl Drop for VirtualCamera {
    fn drop(&mut self) {
        self.close();
    }
}

/// True when the OBS Virtual Camera device is visible to CoreMediaIO.
pub fn obs_installed() -> bool {
    unsafe { avatar_vcam_installed() != 0 }
}
