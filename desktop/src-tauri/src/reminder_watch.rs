//! Local, read-only subscriptions. Only revision metadata reaches a channel.
//! Snapshot reads and actions stay on the authenticated command path.
use super::{ipc_request_at, socket_path, DAEMON_PING_TIMEOUT, DESKTOP_POLL_TIMEOUT};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tauri::{async_runtime, ipc::Channel, State, Webview};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::time::{sleep, timeout, Duration, Instant};

// Match the daemon listener. Allow overlapping mounts when a drawer or a
// workspace changes audience before its previous channel is released.
const MAX_WATCHES: usize = 12;

struct Subscription {
    name: &'static str,
    capability: &'static str,
    request: String,
}

impl Subscription {
    fn reminders(user: &str) -> Self {
        let message = json!({"version":1,"method":"watch_reminders","params":{"user":user}});
        Self {
            name: "reminders",
            capability: "reminder_watch",
            request: format!("{message}\n"),
        }
    }

    fn view(user: &str, view: &str, scope: Value) -> Result<Self, &'static str> {
        // Reject ambiguous scopes at the bridge. The daemon validates date
        // values, range length, membership and permissions on the actual read.
        let size = scope.as_object().ok_or("Invalid view scope")?.len();
        let name = match view {
            "household" if size == 1 && scope["include_personal"].is_boolean() => "household",
            "work" if size == 0 => "work",
            "activity" if size == 0 => "activity",
            "questions" if size == 0 => "questions",
            "owner_work" if size == 0 => "owner_work",
            "session" if size == 0 => "session",
            "conversation" if size == 1 && day(&scope["local_date"]) => "conversation",
            "agenda" if size == 2 && day(&scope["start_day"]) && day(&scope["end_day"]) => "agenda",
            _ => return Err("Invalid view scope"),
        };
        let message = json!({"version":1,"method":"watch_view",
            "params":{"user":user,"view":name,"scope":scope}});
        Ok(Self {
            name,
            capability: "view_watch",
            request: format!("{message}\n"),
        })
    }
}

fn day(value: &Value) -> bool {
    value.as_str().is_some_and(|s| {
        s.len() == 10
            && s.bytes().enumerate().all(|(i, b)| match i {
                4 | 7 => b == b'-',
                _ => b.is_ascii_digit(),
            })
    })
}

// The client shares subscriptions by scope. Rust owns one cancellable task
// for each live handle, including during capability probes and retry delays.
#[derive(Default)]
pub(super) struct Watches(Mutex<HashMap<String, async_runtime::JoinHandle<()>>>);

impl Watches {
    fn start(
        &self,
        watch_id: String,
        subscription: Subscription,
        on_event: Channel<Notice>,
    ) -> Result<(), &'static str> {
        if watch_id.len() != 36 || subscription.request.len() > 512 {
            return Err("Invalid watch");
        }
        let mut tasks = self.0.lock().unwrap();
        tasks.retain(|_, task| !task.inner().is_finished());
        if tasks.len() >= MAX_WATCHES || tasks.contains_key(&watch_id) {
            return Err("Watch unavailable");
        }
        let task = async_runtime::spawn(async move {
            run(&socket_path(), &subscription, |notice| {
                on_event.send(notice).is_ok()
            })
            .await
        });
        tasks.insert(watch_id, task);
        Ok(())
    }

    // A new document cannot release the old document's channels.
    pub(super) fn clear(&self) {
        for (_, task) in self.0.lock().unwrap().drain() {
            task.abort();
        }
    }
}

#[tauri::command]
pub(super) fn watch_reminders(
    webview: Webview,
    watches: State<'_, Watches>,
    user: String,
    watch_id: String,
    on_event: Channel<Notice>,
) -> Result<(), &'static str> {
    if webview.label() != "main" || user.is_empty() {
        return Err("Invalid reminder watch");
    }
    watches.start(watch_id, Subscription::reminders(&user), on_event)
}

#[tauri::command]
pub(super) fn watch_view(
    webview: Webview,
    watches: State<'_, Watches>,
    user: String,
    view: String,
    scope: Value,
    watch_id: String,
    on_event: Channel<Notice>,
) -> Result<(), &'static str> {
    if webview.label() != "main" || user.is_empty() {
        return Err("Invalid view watch");
    }
    watches.start(watch_id, Subscription::view(&user, &view, scope)?, on_event)
}

#[tauri::command]
pub(super) fn unwatch_view(webview: Webview, watches: State<'_, Watches>, watch_id: String) {
    if webview.label() == "main" {
        if let Some(task) = watches.0.lock().unwrap().remove(&watch_id) {
            task.abort();
        }
    }
}

#[tauri::command]
pub(super) fn unwatch_reminders(webview: Webview, watches: State<'_, Watches>, watch_id: String) {
    unwatch_view(webview, watches, watch_id);
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Revision {
    generation: String,
    revision: u64,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub(super) enum Notice {
    Ready(Revision),
    Changed(Revision),
    Heartbeat(Revision),
    Denied,
    #[serde(skip_deserializing)]
    Unsupported,
    #[serde(skip_deserializing)]
    Disconnected,
}

fn watch_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".watch");
    name.into()
}

async fn open(path: &Path, subscription: &Subscription) -> Result<UnixStream, std::io::Error> {
    let mut stream = UnixStream::connect(watch_path(path)).await?;
    stream.write_all(subscription.request.as_bytes()).await?;
    Ok(stream)
}

async fn frame(reader: &mut BufReader<UnixStream>) -> Result<Notice, ()> {
    // Metadata fits well below 512 bytes. Bound an unterminated frame too.
    let mut bytes = Vec::new();
    reader
        .take(512)
        .read_until(b'\n', &mut bytes)
        .await
        .map_err(|_| ())?;
    if bytes.last() != Some(&b'\n') {
        return Err(());
    }
    serde_json::from_slice(&bytes).map_err(|_| ())
}

// Only a positively identified old daemon may select polling. In particular,
// a timeout or denied watch must never turn into a legacy snapshot request.
async fn session(
    path: &Path,
    subscription: &Subscription,
    send: &mut impl FnMut(Notice) -> bool,
) -> Result<(), ()> {
    let capabilities = ipc_request_at(
        path,
        "ping",
        json!({"watch":subscription.name}),
        Some(Instant::now() + DAEMON_PING_TIMEOUT),
    )
    .await
    .map_err(|_| ())?;
    let mut legacy = json!({"service":"alphonse-v2-daemon","status":"ready"});
    if capabilities == legacy {
        send(Notice::Unsupported);
        return Ok(());
    }
    legacy[subscription.capability] = json!(1);
    if capabilities != legacy {
        return Err(());
    }

    let socket = timeout(DAEMON_PING_TIMEOUT, open(path, subscription))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())?;
    let mut reader = BufReader::new(socket);
    let mut generation = None;
    let mut last = 0;
    loop {
        // The service repeats the current revision at least every three seconds.
        let notice = timeout(DESKTOP_POLL_TIMEOUT, frame(&mut reader))
            .await
            .map_err(|_| ())??;
        let update = match &notice {
            Notice::Denied => {
                send(notice);
                return Ok(());
            }
            Notice::Ready(r)
                if generation.is_none()
                    && r.generation.len() == 32
                    && r.generation
                        .bytes()
                        .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                generation = Some(r.generation.clone());
                r
            }
            Notice::Changed(r) | Notice::Heartbeat(r)
                if generation.as_ref() == Some(&r.generation) =>
            {
                r
            }
            _ => return Err(()),
        };
        if update.revision < last || update.revision > (1 << 53) - 1 {
            return Err(());
        }
        last = update.revision;
        if !send(notice) {
            return Ok(());
        }
    }
}

async fn run(path: &Path, subscription: &Subscription, mut send: impl FnMut(Notice) -> bool) {
    let initial = Duration::from_millis(250);
    let mut delay = initial;
    loop {
        let started = Instant::now();
        if session(path, subscription, &mut send).await.is_ok() || !send(Notice::Disconnected) {
            return;
        }
        if started.elapsed() >= DESKTOP_POLL_TIMEOUT {
            delay = initial;
        }
        sleep(delay).await;
        delay = (delay * 2).min(DESKTOP_POLL_TIMEOUT);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::daemon_transport_tests::TestSocket;
    use tokio::net::UnixListener;

    struct Fixture {
        path: TestSocket,
        control: UnixListener,
        watch: UnixListener,
    }

    impl Fixture {
        fn new() -> Self {
            let path = TestSocket::new();
            let control = UnixListener::bind(&path.0).unwrap();
            let watch = UnixListener::bind(watch_path(&path.0)).unwrap();
            Self {
                path,
                control,
                watch,
            }
        }

        async fn ping(&self, view: &str, result: Value) {
            let (mut stream, _) = self.control.accept().await.unwrap();
            let request = read_request(&mut stream).await;
            assert_eq!(request["method"], "ping");
            assert_eq!(request["params"], json!({"watch":view}));
            let response = json!({"ok":true,"result":result});
            stream
                .write_all(response.to_string().as_bytes())
                .await
                .unwrap();
        }

        async fn connect(&self) -> UnixStream {
            self.ping(
                "reminders",
                json!({"service":"alphonse-v2-daemon","status":"ready","reminder_watch":1}),
            )
            .await;
            let (mut stream, _) = self.watch.accept().await.unwrap();
            assert_eq!(
                read_request(&mut stream).await,
                json!({"version":1,"method":"watch_reminders","params":{"user":"owner"}})
            );
            stream
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(watch_path(&self.path.0));
        }
    }

    async fn read_request(stream: &mut UnixStream) -> Value {
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line).await.unwrap();
        serde_json::from_str(&line).unwrap()
    }

    const FIRST: &str = "0123456789abcdef0123456789abcdef";
    const SECOND: &str = "fedcba9876543210fedcba9876543210";

    fn event(kind: &str, generation: &str, revision: u64) -> Value {
        json!({"kind":kind,"generation":generation,"revision":revision})
    }

    #[test]
    fn rejects_missing_and_extra_scope_fields() {
        for (name, scope) in [
            ("reminders", json!({})),
            ("work", json!({"actor":"somebody-else"})),
            ("session", json!({"message_id":"other"})),
            ("work", Value::Null),
            ("household", json!({})),
            ("household", json!({"include_personal":1})),
            (
                "household",
                json!({"include_personal":false,"actor":"other"}),
            ),
            (
                "agenda",
                json!({"start_day":"2026-12-27","end_day":"2026-12-29","include_calendar_events":true}),
            ),
            (
                "agenda",
                json!({"start_day":"2026-12-27","end_day":"tomorrow"}),
            ),
        ] {
            assert!(Subscription::view("owner", name, scope).is_err());
        }
    }

    #[test]
    fn scoped_views_only_forward_metadata_and_deny_without_fallback() {
        async_runtime::block_on(async {
            for (view, scope) in [
                ("conversation", json!({"local_date":"2026-12-28"})),
                ("activity", json!({})),
                ("questions", json!({})),
                ("owner_work", json!({})),
                ("session", json!({})),
                ("household", json!({"include_personal":true})),
                ("household", json!({"include_personal":false})),
                ("work", json!({})),
                (
                    "agenda",
                    json!({"start_day":"2026-12-27","end_day":"2027-01-02"}),
                ),
            ] {
                let subscription = Subscription::view("owner", view, scope.clone()).unwrap();
                let fixture = Fixture::new();
                let path = fixture.path.0.clone();
                let server = async_runtime::spawn(async move {
                    fixture
                        .ping(
                            view,
                            json!({"service":"alphonse-v2-daemon","status":"ready","view_watch":1}),
                        )
                        .await;
                    let (mut stream, _) = fixture.watch.accept().await.unwrap();
                    assert_eq!(
                        read_request(&mut stream).await,
                        json!({"version":1,"method":"watch_view","params":{"user":"owner","view":view,"scope":scope}})
                    );
                    for event in [
                        event("ready", FIRST, 1),
                        event("changed", FIRST, 3),
                        json!({"kind":"denied"}),
                    ] {
                        stream
                            .write_all(format!("{event}\n").as_bytes())
                            .await
                            .unwrap();
                    }
                    assert_eq!(stream.read(&mut [0]).await.unwrap(), 0);
                });
                let mut notices = vec![];
                timeout(
                    Duration::from_secs(2),
                    run(&path, &subscription, |item| {
                        notices.push(serde_json::to_value(item).unwrap());
                        true
                    }),
                )
                .await
                .unwrap();
                server.await.unwrap();
                assert_eq!(
                    notices,
                    [
                        event("ready", FIRST, 1),
                        event("changed", FIRST, 3),
                        json!({"kind":"denied"})
                    ]
                );
            }
        })
    }

    #[test]
    fn reprobes_the_original_view_and_requires_exact_legacy_response_after_rollback() {
        async_runtime::block_on(async {
            let subscription = Subscription::view("owner", "work", json!({})).unwrap();
            let fixture = Fixture::new();
            let path = fixture.path.0.clone();
            let server = async_runtime::spawn(async move {
                fixture
                    .ping(
                        "work",
                        json!({"service":"alphonse-v2-daemon","status":"ready","view_watch":1}),
                    )
                    .await;
                let (mut stream, _) = fixture.watch.accept().await.unwrap();
                assert_eq!(read_request(&mut stream).await["params"]["view"], "work");
                let ready = event("ready", FIRST, 1);
                stream
                    .write_all(format!("{ready}\n").as_bytes())
                    .await
                    .unwrap();
                drop(stream);
                // Another capability is neither support nor permission to poll.
                fixture
                    .ping(
                        "work",
                        json!({"service":"alphonse-v2-daemon","status":"ready","reminder_watch":1}),
                    )
                    .await;
                fixture
                    .ping(
                        "work",
                        json!({"service":"alphonse-v2-daemon","status":"ready"}),
                    )
                    .await;
            });
            let mut notices = vec![];
            timeout(
                Duration::from_secs(3),
                run(&path, &subscription, |item| {
                    notices.push(item);
                    true
                }),
            )
            .await
            .unwrap();
            server.await.unwrap();
            assert!(matches!(
                notices.as_slice(),
                [
                    Notice::Ready(_),
                    Notice::Disconnected,
                    Notice::Disconnected,
                    Notice::Unsupported
                ]
            ));
        })
    }

    #[test]
    fn reconnect_restarts_negotiation_and_uses_a_fresh_generation() {
        async_runtime::block_on(async {
            let fixture = Fixture::new();
            let path = fixture.path.0.clone();
            let server = async_runtime::spawn(async move {
                let mut socket = fixture.connect().await;
                for item in [
                    event("ready", FIRST, 1),
                    event("changed", FIRST, 5),
                    event("heartbeat", FIRST, 5),
                    event("changed", SECOND, 6), // a different generation cannot continue the stream
                ] {
                    socket
                        .write_all(format!("{item}\n").as_bytes())
                        .await
                        .unwrap();
                }
                drop(socket);
                let mut socket = fixture.connect().await;
                let ready = event("ready", SECOND, 1);
                socket
                    .write_all(format!("{ready}\n").as_bytes())
                    .await
                    .unwrap();
                socket.write_all(b"{\"kind\":\"denied\"}\n").await.unwrap();
            });
            let mut notices = Vec::new();
            timeout(
                Duration::from_secs(3),
                run(&path, &Subscription::reminders("owner"), |notice| {
                    notices.push(serde_json::to_value(notice).unwrap());
                    true
                }),
            )
            .await
            .unwrap();
            server.await.unwrap();
            assert_eq!(
                notices,
                [
                    event("ready", FIRST, 1),
                    event("changed", FIRST, 5),
                    event("heartbeat", FIRST, 5),
                    json!({"kind":"disconnected"}),
                    event("ready", SECOND, 1),
                    json!({"kind":"denied"}),
                ]
            );
        })
    }

    #[test]
    fn only_the_legacy_ping_response_allows_fallback() {
        async_runtime::block_on(async {
            let fixture = Fixture::new();
            let path = fixture.path.0.clone();
            let server = async_runtime::spawn(async move {
                fixture.ping("reminders", json!({"status":"ready"})).await;
                fixture.ping("reminders",json!({"service":"alphonse-v2-daemon","status":"ready","reminder_watch":false})).await;
                fixture
                    .ping(
                        "reminders",
                        json!({"service":"alphonse-v2-daemon","status":"ready"}),
                    )
                    .await;
            });
            for _ in 0..2 {
                assert!(
                    session(&path, &Subscription::reminders("owner"), &mut |_| panic!(
                        "invalid ping was accepted"
                    ))
                    .await
                    .is_err()
                );
            }
            let mut notices = Vec::new();
            session(&path, &Subscription::reminders("owner"), &mut |e| {
                notices.push(e);
                true
            })
            .await
            .unwrap();
            server.await.unwrap();
            assert!(matches!(notices.as_slice(), [Notice::Unsupported]));
        })
    }

    #[test]
    fn rejects_payloads_downgrades_and_unterminated_frames() {
        async_runtime::block_on(async {
            for bytes in [
                format!("{{\"kind\":\"ready\",\"generation\":\"{FIRST}\",\"revision\":2,\"items\":[\"private\"]}}\n"),
                "{\"kind\":\"unsupported\"}\n".to_string(),
                format!("{}\n",event("heartbeat", FIRST, 1)),
                format!("{}\n",event("ready", FIRST, 1 << 53)),
                format!("{}\n",event("ready", "invalid", 0)),
                " ".repeat(512),
            ] {
                let fixture = Fixture::new();
                let path = fixture.path.0.clone();
                let server = async_runtime::spawn(async move {
                    let mut socket = fixture.connect().await;
                    socket.write_all(bytes.as_bytes()).await.unwrap();
                    // Keep the socket open. A frame must fail without waiting for EOF.
                    assert_eq!(socket.read(&mut [0]).await.unwrap(), 0);
                });
                let mut unexpected = |_| panic!("unexpected event");
                let subscription = Subscription::reminders("owner");
                let attempt = session(&path, &subscription, &mut unexpected);
                assert!(timeout(Duration::from_secs(2), attempt).await.unwrap().is_err());
                server.await.unwrap();
            }
        })
    }

    #[test]
    fn missing_heartbeat_disconnects_and_a_closed_channel_stops_retries() {
        async_runtime::block_on(async {
            let fixture = Fixture::new();
            let path = fixture.path.0.clone();
            let server = async_runtime::spawn(async move {
                let mut socket = fixture.connect().await;
                let ready = event("ready", FIRST, 0);
                socket
                    .write_all(format!("{ready}\n").as_bytes())
                    .await
                    .unwrap();
                assert_eq!(socket.read(&mut [0]).await.unwrap(), 0);
            });
            let mut notices = Vec::new();
            timeout(
                DESKTOP_POLL_TIMEOUT + Duration::from_secs(2),
                run(&path, &Subscription::reminders("owner"), |e| {
                    let live = !matches!(e, Notice::Disconnected);
                    notices.push(e);
                    live
                }),
            )
            .await
            .unwrap();
            server.await.unwrap();
            assert!(matches!(
                notices.as_slice(),
                [Notice::Ready(_), Notice::Disconnected]
            ));
        })
    }
}
