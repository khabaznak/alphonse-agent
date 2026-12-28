// Added only to the disposable copy. Output filenames are selected by the fixture.
#[tauri::command]
async fn dojo_capture(window: tauri::WebviewWindow, name: String) -> Result<(), String> {
    if name == "compact" {
        return window
            .set_size(tauri::LogicalSize::new(760, 600))
            .map_err(|e| e.to_string());
    }
    if !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-') {
        return Err("bad label".into());
    }
    let path = PathBuf::from(env::var_os("DOJO_OUT").unwrap()).join(name);
    let stem = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
    window
        .with_webview(move |webview| {
            extern "C" {
                fn capture(view: *mut std::ffi::c_void, stem: *const std::ffi::c_char);
            }
            unsafe {
                capture(webview.inner().cast(), stem.as_ptr());
            }
        })
        .map_err(|e| e.to_string())
}
