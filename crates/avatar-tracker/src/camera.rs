//! Webcam capture through the platform camera API (via nokhwa).

use crate::frame::Frame;
use anyhow::{Context, Result, anyhow};
use nokhwa::pixel_format::RgbAFormat;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
    Resolution,
};
use nokhwa::{Camera, query};

/// A camera device visible to the system.
#[derive(Clone, Debug)]
pub struct CameraEntry {
    pub index: u32,
    pub name: String,
}

/// List available cameras.
pub fn list_cameras() -> Result<Vec<CameraEntry>> {
    let infos = query(ApiBackend::Auto).context("query camera devices")?;
    Ok(infos
        .into_iter()
        .filter(|i| !is_virtual_camera(&i.human_name()))
        .map(|i| CameraEntry {
            index: i.index().as_index().unwrap_or(0) as u32,
            name: i.human_name(),
        })
        .collect())
}

/// An open camera stream that yields RGBA frames.
pub struct CameraCapture {
    camera: Camera,
    width: u32,
    height: u32,
}

impl CameraCapture {
    /// Open the camera with the given device index, preferring 720p MJPEG at 30 fps
    /// and falling back to other formats the device supports.
    pub fn open(index: u32) -> Result<Self> {
        let candidates = [
            RequestedFormatType::Closest(CameraFormat::new(
                Resolution::new(1280, 720),
                FrameFormat::MJPEG,
                30,
            )),
            RequestedFormatType::Closest(CameraFormat::new(
                Resolution::new(1280, 720),
                FrameFormat::YUYV,
                30,
            )),
            RequestedFormatType::Closest(CameraFormat::new(
                Resolution::new(640, 480),
                FrameFormat::MJPEG,
                30,
            )),
            RequestedFormatType::AbsoluteHighestFrameRate,
            RequestedFormatType::None,
        ];
        let mut last_err = None;
        for candidate in candidates {
            let format = RequestedFormat::new::<RgbAFormat>(candidate);
            match Camera::new(CameraIndex::Index(index), format) {
                Ok(mut camera) => match camera.open_stream() {
                    Ok(()) => {
                        let res = camera.resolution();
                        return Ok(Self {
                            camera,
                            width: res.width_x,
                            height: res.height_y,
                        });
                    }
                    Err(e) => last_err = Some(anyhow!("start camera stream: {e}")),
                },
                Err(e) => last_err = Some(anyhow!("open camera {index}: {e}")),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow!("open camera {index}: no supported format")))
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Grab the next frame as RGBA8.
    pub fn frame(&mut self) -> Result<Frame> {
        let buffer = self.camera.frame().context("read camera frame")?;
        let image = buffer
            .decode_image::<RgbAFormat>()
            .map_err(|e| anyhow!("decode camera frame: {e}"))?;
        let (w, h) = image.dimensions();
        Ok(Frame::new(w, h, image.into_raw()))
    }
}

impl Drop for CameraCapture {
    fn drop(&mut self) {
        let _ = self.camera.stop_stream();
    }
}

/// Loopback devices are outputs, not webcams.
fn is_virtual_camera(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    name.contains("avatar cam")
        || name.contains("obs virtual")
        || name.contains("v4l2 loopback")
        || name.contains("v4l2loopback")
        || name.contains("dummy video device")
}
