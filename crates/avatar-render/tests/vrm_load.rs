//! Load the bundled VRM sample and check the parsed structure.

use avatar_render::vrm::VrmModel;
use std::path::Path;

#[test]
fn loads_bundled_vrm1_sample() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/avatars/VRM1_Constraint_Twist_Sample.vrm");
    // Avatars are not in git, so a fresh clone has nothing to check here.
    if !path.exists() {
        eprintln!("skipped: {} is missing", path.display());
        return;
    }
    let bytes = std::fs::read(&path).expect("read sample vrm");
    let model = VrmModel::load(&bytes).expect("parse vrm");
    assert!(model.is_vrm1);
    assert!(model.bone("head").is_some());
    assert!(model.bone("hips").is_some());
    assert!(model.bone("leftUpperArm").is_some());
    assert!(model.bone("rightLowerArm").is_some());
    assert!(model.bone("leftEye").is_some());
    assert!(model.expressions.contains_key("aa"));
    assert!(model.expressions.contains_key("blink"));
    assert!(model.expressions.contains_key("happy"));
    assert!(!model.primitives.is_empty());
    assert!(!model.skins.is_empty());
    assert!(!model.images.is_empty());
    // Morph targets must match the vertex count of their primitive.
    for prim in &model.primitives {
        for target in &prim.morph_positions {
            assert_eq!(target.len(), prim.positions.len());
        }
    }
}

#[test]
fn rejects_non_vrm_bytes() {
    assert!(VrmModel::load(b"not a glb file").is_err());
}
