//! Print input/output names and shapes of an ONNX model.

use ort::session::Session;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let dll = args.next().expect("usage: inspect_model <onnxruntime.dll> <model.onnx>");
    let path = args.next().expect("usage: inspect_model <onnxruntime.dll> <model.onnx>");
    let env = ort::environment::init_from(&dll)?.with_name("avatar-cam-inspect").build()?;
    let mut session = Session::builder(&env)?.commit_from_file(&path)?;
    println!("== {path}");
    for input in session.inputs() {
        println!("  input  {} {:?}", input.name(), input.dtype());
    }
    for output in session.outputs() {
        println!("  output {} {:?}", output.name(), output.dtype());
    }
    Ok(())
}
