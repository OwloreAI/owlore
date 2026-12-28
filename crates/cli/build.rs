// The picture of owlore.exe on Windows. Elsewhere a program has none.
fn main() {
    println!("cargo:rerun-if-changed=../../desktop/icons/icon.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let mut r = tauri_winres::WindowsResource::new(); r.set_icon("../../desktop/icons/icon.ico"); r.set("ProductName", "Owlore").set("FileDescription", "Owlore for the terminal");
        r.compile().expect("the icon could not be put into owlore.exe");
    }
}
