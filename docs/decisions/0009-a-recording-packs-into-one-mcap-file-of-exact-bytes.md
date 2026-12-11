# ADR 0009 — A recording packs into one MCAP file, and every message is one file's exact bytes

Status: Accepted (2026-12-01; amended through 2026-12-07 as the build measured it)
Context: a recording is a folder of tens of thousands of small files, which is slow to copy, to move and to hand
over. This record holds the choices behind `rsforge pack`, `unpack`, `extract` and `pack-analysis`, and why each was
made. What the files hold, and every promise of the commands: `docs/contracts/packed-recording.md`.

## Decision

A recording folder becomes ONE file, `<recording>.mcap`, in MCAP (an open log-file format: messages on named
channels with a time each, an index at the end). The commands live in rsforge, beside the HDF5 converter. The
plugin that writes recordings is not changed, and no analysis lane reads a packed file: unpack or extract first.

1. **Every message carries its file's exact bytes.** This is the rule that makes the file checkable: a checker
   reads the file back (a picture through a third-party decoder, on purpose) and compares each message with the
   file on disk (`pack --verify`), and `unpack` gives every file back byte for byte. A packed file is therefore a second form
   of the folder, never a conversion of it.
2. **One per-frame file is one message.** Its channel is its folder plus its file type, its time is the frame's
   capture end time, its sequence number is the frame number. An earlier draft put a `*` in the channel name where
   the frame number stood; a general viewer (Lichtblick 1.31.0) showed no picture from a channel whose name holds
   a star, so the name carries none.
3. **A PNG sits in the standard picture envelope** (ROS 2 `CompressedImage`) with the PNG bytes unchanged inside,
   so a general viewer can show the pictures. A JSON file is marked as JSON. Every other type (EXR, CSV, point and
   event files) is carried bare: a general viewer lists it and cannot draw it.
4. **Three streams, one after another, and a chunk never holds two.** The object list (`TrackedActors`) is written
   first, then the small per-frame JSON files, then everything else in time order. A reader finds each through
   the file's index, never by its place. Why:
   - an extract needs the object list from the recording's start (it stores changes only). Read out of the
     picture chunks, that cost a third to a half of the file on the recordings measured; apart, about 1%;
   - one sensor's metadata over a whole 19.4 GB recording read 99% of the file while the JSON shared chunks with
     pictures.
   The price: a standard tool that checks message order warns about such a file.
5. **Chunks are 16 MiB, compressed with zstd.** Fixed by a size run on about 50 GB of made-up data: of the sizes
   tried, 16 MiB gave the smallest file and index and the fastest opening, with small reads no worse. `pack`
   refuses a single file the reader could not give back (over 4 GiB).
6. **Every file that is not per-frame is an attachment, written last:** each sensor's config, the instance map,
   the session marker, and whole-recording tables.
7. **No start time is written.** The file's times are world time, which restarts when a world loads. A true start
   time needs a change in the plugin and is not part of this decision.
8. **A part says it is a part and carries no session marker.** A file packed with choosing options, and a folder
   written by `extract`, record the terms that chose them, so the checker compares against the folder minus
   exactly that. Without the marker the plugin can never take such a folder for a whole recording and delete it.
   A choosing term that matches nothing is refused: a typo must not quietly make a smaller file.
9. **The analysis folder is a second file** (`<recording>.analysis.mcap`), never part of the recording's file: it
   is derived output, not recording. `pack` leaves it out and counts it.
10. **`pack --delete-source` is safe against accidents and against other programs working normally, and is not a
    defence against a program that deliberately rearranges the recording** (decided 2026-12-07). It always checks
    the file first, deletes only the files the check proved, the session marker first, through opened handles, and
    stops at the first thing that differs. One case of deliberate rearranging is known and left open, and is
    stated on the contract page: a program that could do it could as well delete the recording itself.

New packages: `mcap` (MIT), `zstandard` (BSD-3-Clause), and the picture decoder `mcap-ros2-support` (MIT) as a
normal dependency, so that `pack --verify` works on every install. `mcap` itself requires `lz4`; rsforge offers no
lz4 compression.

## Not decided here

- rsforge's lanes and the viewer reading a packed file natively, without unpacking.
- The plugin writing the file itself while it records.
- A true start time in the file (item 7).
- Sizes beyond what was run: the size run's largest recording was about 51 GB of made-up data.

## What would reopen it

- A reader that needs the bytes changed inside the file (re-encoded pictures, a merged table): that breaks item 1
  and with it the checker and the delete option, which rests on the checker.
- A general viewer that needs another envelope or channel naming to show the pictures (items 2 and 3).
- A change of the layout itself. The layout names end in a version number (`rs-recording/1`) and every reader
  compares the name exactly; the code holds no rule yet for when the number changes (contract page, "Stability").
