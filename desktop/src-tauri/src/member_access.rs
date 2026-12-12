//! Resolve the host Mac login locally and verify the server before sending any
//! user data. This route never starts a daemon or uses the owner's command set.
use serde_json::Value;
use tokio::net::UnixStream;

const DENIED: &str = "member_access_unavailable";

fn login_uid(login: &str) -> Option<u32> {
    let name = std::ffi::CString::new(login).ok()?;
    let mut record = std::mem::MaybeUninit::<libc::passwd>::uninit();
    let mut result = std::ptr::null_mut();
    let mut buffer = vec![0u8; 16384];
    // getpwnam_r writes into our record and scratch buffer. Compare the
    // canonical login while both are still alive. No borrowed data escapes.
    unsafe {
        if libc::getpwnam_r(
            name.as_ptr(),
            record.as_mut_ptr(),
            buffer.as_mut_ptr().cast(),
            buffer.len(),
            &mut result,
        ) != 0
            || result.is_null()
            || (*result).pw_name.is_null()
            || std::ffi::CStr::from_ptr((*result).pw_name) != name.as_c_str()
        {
            return None;
        }
        let uid = (*result).pw_uid;
        (uid != 0 && uid != libc::getuid()).then_some(uid)
    }
}

#[tauri::command]
pub(crate) async fn member_request(
    login: String,
    method: String,
    params: Value,
) -> Result<Value, String> {
    if !matches!(
        method.as_str(),
        "member_open" | "member_status" | "member_close" | "member_context" | "member_ask"
    ) || !params.is_object()
    {
        return Err(DENIED.into());
    }
    let uid = login_uid(&login).ok_or(DENIED)?;
    let path = format!("/tmp/alphonse-members-{uid}/v1.sock");
    let exchange = async {
        let mut stream = UnixStream::connect(path).await.map_err(|_| DENIED)?;
        if stream.peer_cred().map_err(|_| DENIED)?.uid() != uid {
            return Err(DENIED.to_owned());
        }
        crate::ipc_stream(&mut stream, &method, params)
            .await
            .map_err(|err| match err.to_string().as_str() {
                "household_context_revision_conflict" | "member_answer_unavailable" => err.to_string(),
                _ => DENIED.to_owned(),
            })
    };
    if method == "member_ask" {
        exchange.await
    } else {
        tokio::time::timeout(crate::DESKTOP_POLL_TIMEOUT, exchange)
            .await
            .map_err(|_| DENIED)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_ambiguous_logins_and_privileged_commands() {
        assert_eq!(login_uid(""), None);
        assert_eq!(login_uid("root"), None);
        assert_eq!(login_uid("me\0other"), None);
        tauri::async_runtime::block_on(async {
            assert_eq!(
                member_request("someone".into(), "stop".into(), serde_json::json!({})).await,
                Err(DENIED.into())
            );
        });
    }
}
