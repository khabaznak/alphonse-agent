# Voice notes, photos and files

Use a new everyday owner conversation. Alphonse uses the signed-in Codex model
to understand media. Sending shares the selected content with OpenAI. Choose
a model that accepts the input you are sending. If the model cannot read a
file, try a smaller selection, a clearer image or an ordinary text request.

## Desktop

- Choose **Attach files** or paste an image. Ask a question about the selection,
  or send it without a caption.
- Choose **Record voice note**, allow microphone access and select **Stop**.
  Review the recording before sending. Cancel recording or remove an attachment
  to leave it out. Recording starts only when you press the button.
- Choose **Read aloud** under a reply. Use **Stop reading** to interrupt it.
  Pick an installed reading voice in **Settings → Tools**. If voices or
  microphone access are unavailable, the written conversation still works.

Unsent attachments stay in the open app's memory. Closing the app loses them.
A failed submission can be uncertain. Check the conversation before resending.

## Private Telegram

In **Desktop → Settings → Tools → Telegram media**, choose either option and
save. Both start off.

- **Allow cloud processing of Telegram attachments** lets Alphonse download
  attachments in the mapped owner's private chat and send them to Codex.
  Messages declined while the switch is off must be resent after enabling it.
- **Send voice replies on Telegram** requests one voice note with the complete
  written answer as its caption. The Mac uses its installed system speech
  voice. If rendering is unavailable or the answer exceeds the 1,024-character
  caption limit, Alphonse uses text. If a send may already have gone through,
  Alphonse avoids a duplicate retry.

## What a recording can do

A single direct voice note, optionally with a caption, can ask a question or
request a reminder. Telegram reminders are one-time. Desktop reminders appear
while Desktop is open. Alphonse can interpret uploaded audio, forwarded notes,
other files and mixed selections. For an action, give a separate direct
instruction. Use text for other tools. Forwarding metadata and the authorized
sender identify the channel of origin. There is no speaker recognition.

The owner queue keeps the original bytes while the request is pending.
Deleting the queue entry removes its associated media rows. Filenames, the
caption, attachment metadata, decisions and replies can remain in history or
checkpoints. Reattach a file if the next request needs its original contents.

## Supported inputs

Use JPEG, PNG, WebP, GIF, WAV, MP3, Ogg, WebM audio, M4A, PDF on macOS or
UTF-8 text, Markdown or CSV. Format and model support can vary. Avoid video
and password-protected documents. Telegram processes each message separately.

Each submission accepts up to eight files and 8 MiB combined. These bounds
limit copies of untrusted data in memory, local IPC and queue storage.
Each PDF page becomes an image, with eight images or audio clips in total
to bound rasterization and model input. A document that exceeds the available
pages fails as a whole. Split larger documents into smaller batches. The
model's context and the usual owner task budget still apply.

No extra speech model, service, API key or model download is required.
See [the Dojo report](agent-loop/evidence/media-453/README.md) for the
tested environment, costs and limits.
