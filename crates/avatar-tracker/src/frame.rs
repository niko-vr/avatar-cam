//! CPU frame container shared between camera capture and tracking.

/// Letterbox transform from tensor pixels back to image pixels.
#[derive(Clone, Copy, Debug)]
pub struct Letterbox {
    pub scale: f32,
    pub offset_x: f32,
    pub offset_y: f32,
}

impl Letterbox {
    /// Map a tensor pixel coordinate to normalized image coordinates.
    pub fn to_normalized(&self, tx: f32, ty: f32, width: f32, height: f32) -> [f32; 2] {
        [
            (tx - self.offset_x) / self.scale / width,
            (ty - self.offset_y) / self.scale / height,
        ]
    }
}

/// An RGBA8 camera frame.
#[derive(Clone, Debug)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Frame {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        Self { width, height, rgba }
    }

    /// Bilinear RGB sample at pixel coordinates; returns `[r, g, b]` in `0..=255`.
    #[inline]
    pub fn sample_rgb(&self, x: f32, y: f32) -> [f32; 3] {
        let w = self.width as i32;
        let h = self.height as i32;
        let x = x.clamp(0.0, (w - 1) as f32);
        let y = y.clamp(0.0, (h - 1) as f32);
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let p = |px: i32, py: i32| -> [f32; 3] {
            let i = ((py * w + px) * 4) as usize;
            [self.rgba[i] as f32, self.rgba[i + 1] as f32, self.rgba[i + 2] as f32]
        };
        let a = p(x0, y0);
        let b = p(x1, y0);
        let c = p(x0, y1);
        let d = p(x1, y1);
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bot = c[k] + (d[k] - c[k]) * fx;
            out[k] = top + (bot - top) * fy;
        }
        out
    }

    /// Flip left and right in place, like a mirror.
    pub fn mirror(&mut self) {
        let row = self.width as usize * 4;
        if row == 0 {
            return;
        }
        for line in self.rgba.chunks_exact_mut(row) {
            let (pixels, _) = line.as_chunks_mut::<4>();
            pixels.reverse();
        }
    }

    /// Letterbox the frame into a `dst_w x dst_h` RGB float tensor, preserving
    /// aspect ratio and padding with `bias` (black). Returns the scale and
    /// padding offsets in tensor pixels.
    pub fn to_letterboxed_rgb_tensor(
        &self,
        dst_w: usize,
        dst_h: usize,
        scale: f32,
        bias: f32,
        out: &mut Vec<f32>,
    ) -> Letterbox {
        out.clear();
        out.resize(dst_w * dst_h * 3, bias);
        let sx = dst_w as f32 / self.width as f32;
        let sy = dst_h as f32 / self.height as f32;
        let s = sx.min(sy);
        let scaled_w = self.width as f32 * s;
        let scaled_h = self.height as f32 * s;
        let off_x = (dst_w as f32 - scaled_w) * 0.5;
        let off_y = (dst_h as f32 - scaled_h) * 0.5;
        for y in 0..dst_h {
            let fy = (y as f32 + 0.5 - off_y) / s - 0.5;
            if fy < -0.5 || fy > self.height as f32 - 0.5 {
                continue;
            }
            for x in 0..dst_w {
                let fx = (x as f32 + 0.5 - off_x) / s - 0.5;
                if fx < -0.5 || fx > self.width as f32 - 0.5 {
                    continue;
                }
                let rgb = self.sample_rgb(fx, fy);
                let i = (y * dst_w + x) * 3;
                out[i] = rgb[0] * scale + bias;
                out[i + 1] = rgb[1] * scale + bias;
                out[i + 2] = rgb[2] * scale + bias;
            }
        }
        Letterbox {
            scale: s,
            offset_x: off_x,
            offset_y: off_y,
        }
    }

    /// Sample a rotated rectangle crop into a `dst x dst` RGB float tensor.
    /// `center` is in pixels, `half_w`/`half_h` are half extents in pixels, and
    /// `angle` is the clockwise rotation of the crop's x-axis in radians
    /// (image coordinates, y down).
    #[allow(clippy::too_many_arguments)]
    pub fn to_rotated_rect_tensor(
        &self,
        center: [f32; 2],
        half_w: f32,
        half_h: f32,
        angle: f32,
        dst: usize,
        scale: f32,
        bias: f32,
        out: &mut Vec<f32>,
    ) {
        out.clear();
        out.reserve(dst * dst * 3);
        let (sin, cos) = angle.sin_cos();
        let step_x = half_w * 2.0 / dst as f32;
        let step_y = half_h * 2.0 / dst as f32;
        for v in 0..dst {
            let ly = (v as f32 + 0.5 - dst as f32 * 0.5) * step_y;
            for u in 0..dst {
                let lx = (u as f32 + 0.5 - dst as f32 * 0.5) * step_x;
                let sx = center[0] + lx * cos - ly * sin;
                let sy = center[1] + lx * sin + ly * cos;
                let rgb = self.sample_rgb(sx, sy);
                out.push(rgb[0] * scale + bias);
                out.push(rgb[1] * scale + bias);
                out.push(rgb[2] * scale + bias);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_reverses_pixels_not_channels() {
        let mut f = Frame::new(2, 1, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        f.mirror();
        assert_eq!(f.rgba, [5, 6, 7, 8, 1, 2, 3, 4]);
    }

    #[test]
    fn letterbox_keeps_aspect_and_pads_black() {
        let f = Frame::new(4, 2, vec![255; 32]);
        let mut out = Vec::new();
        let lb = f.to_letterboxed_rgb_tensor(4, 4, 1.0 / 255.0, 0.0, &mut out);
        assert_eq!((lb.scale, lb.offset_y), (1.0, 1.0));
        assert_eq!(out[0], 0.0);
        assert!((out[4 * 3] - 1.0).abs() < 1e-6);
    }
}
