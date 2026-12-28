use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};
use tauri::{AppHandle, Manager};
use tauri_plugin_shell::ShellExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::UnixStream;
use tokio::time::{sleep_until, timeout_at, Duration, Instant};

mod reminder_watch;

// A typed authority transport building block. It is deliberately not exposed
// to the webview or connected to owner submissions until the Desktop origin,
// protected application code and service provisioning are established.
#[cfg(target_os = "macos")]
mod authority_client;
#[cfg(target_os = "macos")]
mod protected_navigation;
#[cfg(target_os = "macos")]
mod owner_bash_settings;
#[cfg(target_os = "macos")]
mod protected_owner_ingress;

const PROTOCOL_VERSION: u8 = 1;
const DAEMON_PING_TIMEOUT: Duration = Duration::from_secs(2);
const DESKTOP_POLL_TIMEOUT: Duration = Duration::from_secs(5);
const DAEMON_STARTUP_TIMEOUT: Duration = Duration::from_secs(45);
const DAEMON_PROBE_INTERVAL: Duration = Duration::from_millis(150);
// React may request readiness again while a cold sidecar is still starting.
// Serialize those attempts so only one child daemon is launched.
static ENSURE_DAEMON_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tauri::command]
fn desktop_diagnostic_mode() -> String {
    env::var("ALPHONSE_DESKTOP_DIAGNOSTIC_MODE").unwrap_or_else(|_| "normal".to_owned())
}

#[tauri::command]
fn desktop_diagnostic_project_id() -> String {
    env::var("ALPHONSE_DESKTOP_DIAGNOSTIC_PROJECT_ID").unwrap_or_default()
}

#[tauri::command]
async fn ensure_daemon(app: AppHandle) -> Result<(), String> {
    let _guard = ENSURE_DAEMON_LOCK.lock().await;
    connect_or_start_daemon(
        &socket_path(),
        DAEMON_STARTUP_TIMEOUT,
        DAEMON_PING_TIMEOUT,
        || start_daemon(&app),
    )
    .await
}

fn start_daemon(app: &AppHandle) -> Result<(), String> {
    if cfg!(debug_assertions) {
        let project_root = development_project_root();
        let python = project_root.join(".venv").join("bin").join("python");
        let executable = if python.is_file() { python } else { PathBuf::from("python3") };
        Command::new(executable)
            .args(["-m", "alphonse.agent_v2.daemon"])
            .current_dir(project_root)
            .spawn()
            .map_err(|error| format!("could not start the development daemon: {error}"))?;
    } else {
        app.shell()
            .sidecar("alphonse-daemon")
            .map_err(|error| format!("bundled daemon unavailable: {error}"))?
            .spawn()
            .map_err(|error| format!("could not start bundled daemon: {error}"))?;
    }
    Ok(())
}

async fn connect_or_start_daemon(
    path: &Path,
    startup_timeout: Duration,
    ping_timeout: Duration,
    start: impl FnOnce() -> Result<(), String>,
) -> Result<(), String> {
    // A bundled one-file Python daemon may need time to unpack on cold start.
    let deadline = Instant::now() + startup_timeout;
    let mut start = Some(start);
    while Instant::now() < deadline {
        let probe_deadline = deadline.min(Instant::now() + ping_timeout);
        let result = ipc_request_at(path, "ping", json!({}), Some(probe_deadline)).await;
        match (result, start.take()) {
            (Ok(_), _) => return Ok(()),
            (Err(error), Some(start)) if error.listener_absent() => start()?,
            _ => {}
        }
        // Only a missing listener on the initial probe can cause a launch.
        // A slow daemon gets the same startup window to respond.
        sleep_until(deadline.min(Instant::now() + DAEMON_PROBE_INTERVAL)).await;
    }
    Err("Alphonse daemon did not become ready".into())
}

fn development_project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|path| path.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

#[tauri::command]
async fn daemon_request(method: String, params: Value) -> Result<Value, String> {
    ipc_request(&method, params).await
}

#[tauri::command]
fn open_account_consent(url: String) -> Result<(), String> {
    let parsed = tauri::Url::parse(&url).map_err(|_| "Invalid consent URL")?;
    if parsed.scheme() != "https" || !parsed.username().is_empty() || parsed.password().is_some()
        || !matches!(parsed.host_str(), Some("accounts.google.com") | Some("login.microsoftonline.com")) {
        return Err("Unsupported consent URL".into());
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open").arg(url).spawn().map_err(|_| "Could not open consent browser")?;
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    { Err("Account consent browser is currently supported on macOS".into()) }
}

#[tauri::command]
async fn stop_daemon() -> Result<(), String> {
    ipc_request("stop", json!({})).await.map(|_| ())
}

#[tauri::command]
fn show_in_finder(path: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let root = PathBuf::from(path);
        if !root.is_dir() {
            return Err("Project directory is unavailable".into());
        }
        let status = Command::new("open")
            .arg(&root)
            .status()
            .map_err(|error| format!("Could not open Finder: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err("Finder could not open the project directory".into())
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Err("Show in Finder is available on macOS only".into())
    }
}

#[tauri::command]
async fn play_alert_sound(path: String) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        let configured = path.trim();
        let mut command = if configured.is_empty() {
            let mut command = Command::new("/usr/bin/osascript");
            command.args(["-e", "beep 1"]);
            command
        } else {
            let sound = PathBuf::from(configured);
            if !sound.is_file() {
                return Err("Selected notification sound is unavailable".into());
            }
            let mut command = Command::new("/usr/bin/afplay");
            command.arg(sound);
            command
        };
        // The player can launch and then fail to decode the file or open the
        // output device. Reap it off the UI thread so Desktop can show that failure.
        let status = tauri::async_runtime::spawn_blocking(move || command.status())
            .await
            .map_err(|_| "Could not check alert playback")?
            .map_err(|error| format!("Could not play alert sound: {error}"))?;
        if status.success() {
            Ok(())
        } else {
            Err("Alert playback failed".into())
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        Err("Alert playback is available on macOS only".into())
    }
}

async fn ipc_request(method: &str, params: Value) -> Result<Value, String> {
    let deadline = match method {
        "ping" => Some(Instant::now() + DAEMON_PING_TIMEOUT),
        "current_user"
        | "desktop_poll"
        | "desktop_widget_context"
        | "owner_reminder_watch_snapshot"
        | "desktop_view_snapshot"
        | "experimental_owner_status"
        | "experimental_owner_composer_list"
        | "experimental_owner_steer_list"
        | "experimental_owner_followup_list" => Some(Instant::now() + DESKTOP_POLL_TIMEOUT),
        _ => None,
    };
    ipc_request_at(&socket_path(), method, params, deadline)
        .await
        .map_err(|error| error.to_string())
}

#[derive(Debug)]
enum IpcError {
    Connect(io::Error),
    Timeout,
    Request(String),
}

impl IpcError {
    fn listener_absent(&self) -> bool {
        matches!(self, Self::Connect(error)
            if matches!(error.kind(), io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused))
    }
}

impl std::fmt::Display for IpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Connect(error) => write!(f, "daemon unavailable: {error}"),
            Self::Timeout => f.write_str("Alphonse daemon did not respond in time"),
            Self::Request(error) => f.write_str(error),
        }
    }
}

async fn ipc_request_at(
    path: &Path,
    method: &str,
    params: Value,
    deadline: Option<Instant>,
) -> Result<Value, IpcError> {
    let exchange = ipc_exchange(path, method, params);
    match deadline {
        Some(deadline) => timeout_at(deadline, exchange)
            .await
            .map_err(|_| IpcError::Timeout)?,
        None => exchange.await,
    }
}

async fn ipc_exchange(path: &Path, method: &str, params: Value) -> Result<Value, IpcError> {
    let mut stream = UnixStream::connect(path).await.map_err(IpcError::Connect)?;
    let request = json!({
        "version": PROTOCOL_VERSION,
        "request_id": format!("desktop-{}", method),
        "method": method,
        "params": params,
    });
    let encoded = format!(
        "{}\n",
        serde_json::to_string(&request).map_err(|error| IpcError::Request(error.to_string()))?
    );
    stream
        .write_all(encoded.as_bytes())
        .await
        .map_err(|error| IpcError::Request(error.to_string()))?;
    let mut bytes = Vec::new();
    stream
        .read_to_end(&mut bytes)
        .await
        .map_err(|error| IpcError::Request(error.to_string()))?;
    let response: Value = serde_json::from_slice(&bytes)
        .map_err(|error| IpcError::Request(format!("invalid daemon response: {error}")))?;
    if response.get("ok").and_then(Value::as_bool) != Some(true) {
        return Err(IpcError::Request(
            response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("daemon request failed")
                .to_owned(),
        ));
    }
    Ok(response.get("result").cloned().unwrap_or_else(|| json!({})))
}

fn socket_path() -> PathBuf {
    env::var_os("ALPHONSE_V2_SOCKET_PATH")
        .map(PathBuf::from)
        .or_else(|| dirs_home().map(|home| home.join(".alphonse").join("v2-daemon.sock")))
        .unwrap_or_else(|| PathBuf::from("/tmp/alphonse-v2-daemon.sock"))
}

fn dirs_home() -> Option<PathBuf> {
    env::var_os("HOME").map(PathBuf::from)
}

fn main() {
    let mut context = tauri::generate_context!();
    // Only the embedded, protected release uses authority. Install its
    // navigation handlers at window creation, before any page can load.
    #[cfg(target_os = "macos")]
    let protected_owner = cfg!(feature = "protected-owner") && !cfg!(debug_assertions);
    #[cfg(target_os = "macos")]
    if protected_owner {
        for window in &mut context.config_mut().app.windows {
            if window.label == "main" {
                window.create = false;
            }
        }
    }
    tauri::Builder::default()
        .manage(reminder_watch::Watches::default())
        .on_page_load(|view, page| {
            if view.label() == "main" && page.event() == tauri::webview::PageLoadEvent::Started {
                view.state::<reminder_watch::Watches>().clear();
            }
        })
        .on_window_event(|window, event| {
            if window.label() == "main" && matches!(event, tauri::WindowEvent::Destroyed) {
                window.state::<reminder_watch::Watches>().clear();
            }
        })
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .setup(move |app| {
            #[cfg(target_os = "macos")]
            if protected_owner {
                use protected_navigation::{destination, open_external, Destination};
                use tauri::webview::NewWindowResponse;

                let config = app.config().app.windows.iter().find(|window| window.label == "main")
                    .ok_or("protected main window is unavailable")?;
                tauri::WebviewWindowBuilder::from_config(&*app, config)?
                    .on_navigation(|url| match destination(url) {
                        Destination::Application => true,
                        Destination::ExternalWeb => { open_external(url); false }
                        Destination::Denied => false,
                    })
                    .on_new_window(|url, _features| {
                        open_external(&url);
                        NewWindowResponse::Deny
                    })
                    .build()?;
            }
            let _ = app;
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            desktop_diagnostic_mode,
            desktop_diagnostic_project_id,
            ensure_daemon,
            daemon_request,
            reminder_watch::watch_reminders,
            reminder_watch::unwatch_reminders,
            reminder_watch::watch_view,
            reminder_watch::unwatch_view,
            open_account_consent,
            stop_daemon,
            show_in_finder,
            play_alert_sound
        ])
        .run(context)
        .expect("error while running Alphonse Desktop");
}

#[cfg(test)]
mod daemon_transport_tests {
    use super::*;
    use std::os::unix::fs::DirBuilderExt;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncBufReadExt, BufReader};
    use tokio::net::UnixListener;

    pub(super) struct TestSocket(pub(super) PathBuf);

    impl TestSocket {
        pub(super) fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = Path::new("/tmp").join(format!(
                "alphonse-ipc-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
            Self(dir.join("daemon.sock"))
        }
    }

    impl Drop for TestSocket {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
            let _ = std::fs::remove_dir(self.0.parent().unwrap());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn alert_rejects_missing_and_undecodable_audio() {
        let temp = TestSocket::new();
        let path = temp.0.to_str().unwrap().to_owned();
        tauri::async_runtime::block_on(async {
            let missing = play_alert_sound(path.clone()).await;
            assert_eq!(missing.unwrap_err(), "Selected notification sound is unavailable");
            std::fs::write(&temp.0, b"invalid audio").unwrap();
            let invalid = play_alert_sound(path).await;
            assert_eq!(invalid.unwrap_err(), "Alert playback failed");
        });
    }

    async fn respond_to_ping(listener: &UnixListener) {
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut line = String::new();
        BufReader::new(&mut stream)
            .read_line(&mut line)
            .await
            .unwrap();
        let request: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(request["method"], "ping");
        stream
            .write_all(br#"{"ok":true,"result":{"status":"ready"}}"#)
            .await
            .unwrap();
    }

    #[test]
    fn ready_listener_does_not_spawn_a_daemon() {
        tauri::async_runtime::block_on(async {
            let path = TestSocket::new();
            let listener = UnixListener::bind(&path.0).unwrap();
            let server =
                tauri::async_runtime::spawn(async move { respond_to_ping(&listener).await });
            connect_or_start_daemon(
                &path.0,
                Duration::from_secs(1),
                Duration::from_secs(1),
                || panic!("a responsive listener must not start a sidecar"),
            )
            .await
            .unwrap();
            server.await.unwrap();
        });
    }

    #[test]
    fn absent_listener_starts_a_daemon_once() {
        tauri::async_runtime::block_on(async {
            for stale_socket in [false, true] {
                let path = TestSocket::new();
                if stale_socket {
                    drop(UnixListener::bind(&path.0).unwrap());
                }
                connect_or_start_daemon(
                    &path.0,
                    Duration::from_secs(2),
                    Duration::from_secs(1),
                    || {
                        if stale_socket {
                            std::fs::remove_file(&path.0).unwrap();
                        }
                        let listener = UnixListener::bind(&path.0).unwrap();
                        tauri::async_runtime::spawn(async move { respond_to_ping(&listener).await });
                        Ok(())
                    },
                )
                .await
                .unwrap();
            }
        });
    }

    #[test]
    fn connected_daemon_can_recover_after_ping_timeout_without_a_duplicate() {
        tauri::async_runtime::block_on(async {
            let path = TestSocket::new();
            let listener = UnixListener::bind(&path.0).unwrap();
            let server = tauri::async_runtime::spawn(async move {
                let (_stalled, _) = listener.accept().await.unwrap();
                respond_to_ping(&listener).await;
            });
            connect_or_start_daemon(
                &path.0,
                Duration::from_secs(3),
                Duration::from_millis(100),
                || panic!("a stalled ping must not start a sidecar"),
            )
            .await
            .unwrap();
            server.await.unwrap();
        });
    }

    #[test]
    fn stalled_periodic_read_has_a_deadline() {
        tauri::async_runtime::block_on(async {
            let path = TestSocket::new();
            let _listener = UnixListener::bind(&path.0).unwrap();
            let result = ipc_request_at(
                &path.0,
                "desktop_widget_context",
                json!({}),
                Some(Instant::now() + Duration::from_millis(50)),
            )
            .await;
            assert!(matches!(result, Err(IpcError::Timeout)));
        });
    }
}
