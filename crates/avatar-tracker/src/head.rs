//! Head rotation from 3D face landmarks: weighted similarity fit against the MediaPipe
//! canonical face model.
//!
//! Ported from GPA-N/lightweight-cpu-vtuber-tracker (`crates/pose/src/fit.rs`, MIT),
//! see `licenses/lightweight-cpu-vtuber-tracker-MIT.txt`.

use avatar_core::motion::HeadPose;
use nalgebra::{Matrix3, Vector3};

/// Weighted RMS fit error divided by the eye distance; only rejects garbage.
const RESIDUAL_LIMIT: f64 = 0.12;

/// The 33-point procrustes basis from MediaPipe (geometry_pipeline_metadata_landmarks.pbtxt).
const BASIS: [(usize, f64); 33] = [
    (4, 0.070909939706326), (6, 0.032100144773722), (10, 0.008446550928056), (33, 0.058724168688059),
    (54, 0.007667080033571), (67, 0.009078059345484), (117, 0.009791937656701), (119, 0.014565368182957),
    (121, 0.018591361120343), (127, 0.005197994410992), (129, 0.120625205338001), (132, 0.005560018587857),
    (133, 0.05328618362546), (136, 0.066890455782413), (143, 0.014816547743976), (147, 0.014262833632529),
    (198, 0.025462191551924), (205, 0.047252278774977), (263, 0.058724168688059), (284, 0.007667080033571),
    (297, 0.009078059345484), (346, 0.009791937656701), (348, 0.014565368182957), (350, 0.018591361120343),
    (356, 0.005197994410992), (358, 0.120625205338001), (361, 0.005560018587857), (362, 0.05328618362546),
    (365, 0.066890455782413), (372, 0.014816547743976), (376, 0.014262833632529), (420, 0.025462191551924),
    (425, 0.047252278774977),
];

/// Fit the head rotation. `landmarks` are in pixels (y down, z towards the scene).
/// Returns `None` when the points do not look like a face.
pub fn fit_head(canonical: &[[f32; 3]], landmarks: &[[f32; 3]]) -> Option<HeadPose> {
    if landmarks.len() < 468 || canonical.len() < 468 {
        return None;
    }
    let to_frame = |p: &[f32; 3]| Vector3::new(p[0] as f64, -p[1] as f64, -p[2] as f64);
    let z_eyes = (to_frame(&landmarks[33]).z + to_frame(&landmarks[263]).z) * 0.5;
    if to_frame(&landmarks[4]).z <= z_eyes {
        return None;
    }

    let points: Vec<_> = BASIS
        .iter()
        .map(|&(i, w)| (w, Vector3::from(canonical[i]).cast::<f64>(), to_frame(&landmarks[i])))
        .collect();
    let w_sum: f64 = points.iter().map(|p| p.0).sum();
    let c_src = points.iter().fold(Vector3::zeros(), |acc, p| acc + p.1 * p.0) / w_sum;
    let c_dst = points.iter().fold(Vector3::zeros(), |acc, p| acc + p.2 * p.0) / w_sum;

    let mut h = Matrix3::zeros();
    let mut src_energy = 0.0;
    for (w, src, dst) in &points {
        let src = src - c_src;
        h += src * (dst - c_dst).transpose() * *w;
        src_energy += w * src.norm_squared();
    }
    let svd = h.svd(true, true);
    let (u, v) = (svd.u?, svd.v_t?.transpose());
    let d = (v * u.transpose()).determinant().signum();
    let r = v * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, d)) * u.transpose();
    let sv = svd.singular_values;
    let scale = (sv[0] + sv[1] + d * sv[2]) / src_energy;

    let err2: f64 = points
        .iter()
        .map(|(w, src, dst)| w * ((dst - c_dst) - r * (src - c_src) * scale).norm_squared())
        .sum();
    let eye = (to_frame(&landmarks[33]) - to_frame(&landmarks[263])).norm();
    let residual = (err2 / w_sum).sqrt() / eye;
    if !(residual <= RESIDUAL_LIMIT) {
        return None;
    }

    // R = Ry(yaw) Rx(-pitch) Rz(-roll): the same order the renderer applies.
    Some(HeadPose {
        yaw: r[(0, 2)].atan2(r[(2, 2)]) as f32,
        pitch: r[(1, 2)].clamp(-1.0, 1.0).asin() as f32,
        roll: -r[(1, 0)].atan2(r[(1, 1)]) as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Rotation3;

    fn canonical() -> Vec<[f32; 3]> {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/models/canonical_face_model.obj");
        crate::face::load_canonical_obj(std::path::Path::new(path)).unwrap()
    }

    fn project(canonical: &[[f32; 3]], yaw: f32, pitch: f32, roll: f32, z_gain: f32) -> Vec<[f32; 3]> {
        let r = Rotation3::from_axis_angle(&Vector3::y_axis(), yaw.to_radians())
            * Rotation3::from_axis_angle(&Vector3::x_axis(), -pitch.to_radians())
            * Rotation3::from_axis_angle(&Vector3::z_axis(), -roll.to_radians());
        canonical
            .iter()
            .map(|p| {
                let q = r * Vector3::from(*p) * 12.0;
                [q.x + 640.0, -q.y + 360.0, -q.z * z_gain]
            })
            .collect()
    }

    #[test]
    fn recovers_combined_rotation() {
        let c = canonical();
        for (yaw, pitch, roll) in [(0.0, 0.0, 0.0), (30.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, -25.0), (-35.0, -15.0, 10.0)] {
            let p = fit_head(&c, &project(&c, yaw, pitch, roll, 1.0)).expect("fit");
            assert!((p.yaw.to_degrees() - yaw).abs() < 0.5, "yaw {} want {yaw}", p.yaw.to_degrees());
            assert!((p.pitch.to_degrees() - pitch).abs() < 0.5, "pitch {} want {pitch}", p.pitch.to_degrees());
            assert!((p.roll.to_degrees() - roll).abs() < 0.5, "roll {} want {roll}", p.roll.to_degrees());
        }
    }

    #[test]
    fn tolerates_compressed_depth() {
        let c = canonical();
        let p = fit_head(&c, &project(&c, 20.0, 0.0, 0.0, 0.58)).expect("fit");
        assert!((p.yaw.to_degrees() - 20.0).abs() < 10.0);
    }

    #[test]
    fn rejects_mirrored_depth() {
        let c = canonical();
        assert!(fit_head(&c, &project(&c, 0.0, 0.0, 0.0, -1.0)).is_none());
    }
}
