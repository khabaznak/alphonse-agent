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
  In **Settings → Tools**, preview installed voices and select separate
  Spanish and English voices for this device. Automatic selection uses the
  response language when available. If a matching local voice is missing,
  the text remains available.

Unsent attachments stay in the open app's memory. Closing the app loses them.
A failed submission can be uncertain. Check the conversation before resending.

## Private Telegram

In **Desktop → Settings → Tools → Telegram media**, choose either option and
save. Both start off.

- **Allow cloud processing of Telegram attachments** lets Alphonse download
  attachments in the mapped owner's private chat and send them to Codex.
  Messages declined while the switch is off must be resent after enabling it.
- **Send voice replies on Telegram** requests one voice note with the complete
  written answer as its caption. Preview and select a local Spanish or English
  voice for Telegram separately from Desktop. The Mac uses the recorded
  language to pick an installed voice. Without a language tag it uses the
  device default. If rendering is unavailable or the answer exceeds the 1,024-character
  caption limit, Alphonse uses text. Speech omits presentation markup while
  the written caption keeps the original reply. Ambiguous signs before
  numbers at the start of a line and unsupported speech commands also
  trigger text delivery. If a send may already have gone through,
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

## Image history

New Desktop photos have a local copy in the owner's private conversation.
Select an image to enlarge it. An older photo whose original bytes are gone
can appear as unavailable. Alphonse does not download old photos to restore them.

**Telegram image saving starts off for each private chat.** To save new
photos, go to **Settings → Tools → Telegram images in Desktop history** and
choose **Save new images** for that chat. This choice is separate from cloud
processing. Choose **Stop saving** and confirm **Stop and delete copies** to
remove that chat's local history copies. Save only photos you are authorized
to keep. Messages marked as forwarded, bot-mediated or sent on behalf of
another account are excluded from image history. This does not establish
ownership of an unmarked upload or change your cloud processing choice.

For each enabled private chat, Alphonse encrypts retained Telegram image
bytes with a separate key in the credential vault. Without access to that
key, the app skips new history copies and cannot open saved ones. Ordinary
processing still works. This protection covers retained image bytes only.
The input queue, captions, filenames and processing records are separate.

Removing the conversation event removes the local history copy. Telegram
images are also removed when the linked address is removed or reassigned,
chat access is withdrawn, the integration is disabled or credentials rotate.
These changes affect the live conversation database. Backups, SQLite storage
remnants, in-flight processing and provider copies have separate lifetimes.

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
tested environment, costs and limits. See the [bilingual voice and image
checks](agent-loop/dojo-hands-free-media.md) for the latest local tests.
