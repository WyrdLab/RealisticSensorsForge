# Packed recording contract — one recording folder as one MCAP file

**Status:** active, 2026-12-07. Each promise below names the test in `tests/test_pack*.py` that holds it; the page is
true of the code with which those tests pass. Last checked by the whole of `tests/test_pack*.py` passing on Linux with
Python 3.12, `mcap` 1.6.0, `zstandard` 0.25.0 and `mcap-ros2-support` 0.6.0 (the tests marked Windows only are skipped
there and were not run), and by hand on copies of stage recordings (S09, and L00 with its analysis folder: packed with
`--verify`, unpacked and compared, identical; frames 2 to 4 extracted) and of a six-sensor recording (the worked
example of the sensor tools README). **Audience:** anyone who opens a packed file with another tool, or scripts the
commands below. Why the layout is as it is: [ADR 0009](../decisions/0009-a-recording-packs-into-one-mcap-file-of-exact-bytes.md).
Companion to [capture-input.md](./capture-input.md) (what the plugin writes into a recording folder)
and [lane-output.md](./lane-output.md) (what rsforge's **lanes**, its analysis programs, one per kind of sensor, write
into `analysis_output`).

**How to read the marks.** Each promise ends with what holds it:

- `[test: test_x.py::name]` — a test in `tests/` that fails when the promise breaks. "(Windows only)" or "(POSIX
  only)" marks a test that is skipped elsewhere; the Windows-only tests were not run for this page.
- `[read]` — what the code does today, read in it when the page was last checked (the status line); no test holds it.
- `[unverified]` — not checked for this page.

**Changes** — newest first:

- **2026-12-07** — first published.

---

## 1. What this is

A **recording** is one folder the RealisticSensors plugin writes while it records: one subfolder per sensor with a
file per frame, a `TrackedActors/` folder (where every tracked object is, per frame), whole-recording files, and the
**session marker** `.rs_session`, a small file at the recording's root that says "the plugin made this folder"
(`capture-input.md` has the full layout). A recording can hold tens of thousands of files.

**MCAP** is an open file format for logged data: one file holds **messages** (each with a time, on a named **channel**
whose name is its **topic**) and **attachments** (named blobs of bytes), packed into compressed blocks called
**chunks**, with an index at the end of the file (the **summary**) so a reader can jump to what it wants. Any MCAP
library or viewer opens it; see mcap.dev.

`rsforge pack <recording>` writes the whole recording into one file, `<recording>.mcap`, beside the folder. Its
**layout** (which file becomes what inside the MCAP file) is named `rs-recording/1`. `rsforge unpack` gives the folder
back, every file byte for byte. `rsforge extract` gives back chosen sensors inside a time or frame range, as a folder
rsforge's lanes read. `rsforge pack-analysis <recording>` writes the recording's analysis folder
(`<recording>/analysis_output`, what rsforge's lanes wrote) into a second file, `<recording>.analysis.mcap`, of the
layout `rs-analysis/1`; `rsforge unpack` gives that folder back too. `rsforge unpack --recover` reads a file that was
cut off. `rsforge pack --delete-source` deletes the recording's files once the packed file is proven (section 5.5).

Worked examples of every command: [the sensor tools README](../../src/rsforge/sensor_tools/README.md#one-file-per-recording),
"One file per recording".

## 2. The layout `rs-recording/1`

### 2.1 Which file is a message and which an attachment

A **per-frame file** is a file whose name is six or more ASCII digits, a dot and an extension of letters, digits and
`_`, where the digits are the plain six-digit form of a number no larger than 4,294,967,295: `000012.png` is one,
`0000012.png` and `12.png` are not [test: test_pack.py::test_a_frame_file_without_a_time_is_a_counted_attachment].
A per-frame file with a time is a **message**. Its time is the `capture_end_ns` (the world time of the frame's render,
in nanoseconds; `capture-input.md` §4) read from a JSON file beside it. With `<parent>` the folder above the file's
folder (the sensor's folder for a sensor's output):

- in a folder named `TrackedActors`: the file's own `TrackedActors/<digits>.json`;
- in a folder named `FrameCosts`: `<parent>/TrackedActors/<digits>.json`, the TrackedActors frame of the same number;
- anywhere else: `<parent>/metadata/<digits>.json`, so a sensor's `metadata/` file stamps itself and every output of
  that sensor.

[test: test_pack.py::test_messages_carry_their_times_and_the_metadata_has_no_start_time,
test_pack.py::test_the_topic_of_each_kind_of_file]

A time is an integer from 0 to 2^64 − 1; `true`, a fraction or text is no time
[test: test_pack.py::test_a_time_that_is_not_an_integer_is_no_time]. A `.png` whose time in whole seconds is above
2^31 − 1 gets no time (the picture envelope's stamp cannot hold it), while the other files of that frame keep theirs
[test: test_pack_contract.py::test_a_png_whose_seconds_overflow_the_stamp_is_an_unstamped_attachment]. A per-frame file
without a time is carried as an attachment and counted as **unstamped**; it is never given an invented time
[test: test_pack.py::test_a_frame_file_without_a_time_is_a_counted_attachment]. So a frame file nested two folders
below a sensor, whose `<parent>` holds no `metadata/`, is an unstamped attachment [read]. The `unstamped` count also
counts an attachment whose name only looks like a frame's, such as `0000012.png` (seven digits), which is no per-frame
file [test: test_pack_contract.py::test_a_frame_named_file_that_is_no_per_frame_file_is_counted_as_unstamped].

Every other file of the recording (each sensor's `sensor_config.json`, the instance map, the session marker,
whole-recording tables such as `imu_data.csv` and `dvs_diagnostic.csv`) is an **attachment** [test:
test_pack.py::test_round_trip_and_the_checker_passes].

### 2.2 A message: topic, time, sequence, body

- **Topic:** the file's folder and its extension, `<folder>.<ext>`: `L00_Host/RGB/rgb.png`, `TrackedActors.json`; a
  file at the recording's root has the topic `.<ext>`. A topic is read back by its LAST dot (an extension never holds
  one), so a folder with a dot in its name comes back exactly [test: test_pack.py::test_the_topic_of_each_kind_of_file].
  No topic holds `*`: `pack` refuses a name that holds one [test: test_pack.py::test_a_name_holding_a_star_is_refused_by_pack
  (POSIX only)].
- **Sequence:** the frame number, the digits of the file name.
- **Log time and publish time:** both the file's time (2.1) [test:
  test_pack.py::test_messages_carry_their_times_and_the_metadata_has_no_start_time].
- **Body and channel**, by extension, case-sensitive [test:
  test_pack_contract.py::test_each_channel_s_encoding_and_schema_follow_its_extension]:
  - `.png`: the channel's message encoding is `cdr` and its schema is `sensor_msgs/msg/CompressedImage` (schema
    encoding `ros2msg`, the ROS 2 message definition with its `std_msgs/Header` and `builtin_interfaces/Time`). The
    body is that ROS 2 message in **CDR** (the byte encoding ROS 2 messages travel in), little-endian (it starts with the bytes `00 01 00 00`): `header.stamp` is the
    message's time in seconds and nanoseconds, `header.frame_id` is `<parent>` (the sensor, such as `Host/RGB`),
    `format` is `png`, and `data` is the PNG file's bytes, unchanged [test:
    test_pack_contract.py::test_a_picture_message_is_the_png_in_its_envelope,
    test_pack.py::test_wrapper_at_every_alignment]. This envelope is the one general MCAP viewers read pictures from; it
    was seen by hand in one viewer, Lichtblick 1.31.0, which showed the PNG pictures [unverified by any test].
  - `.json`: message encoding `json`, no schema; the body is the file's bytes.
  - any other extension (`exr`, `csv`, `bin`, `label`, a `JSON` in capitals ...): the message encoding is the
    extension itself, no schema; the body is the file's bytes.

### 2.3 Three streams, one after another

The messages lie in three **streams**, written one after another, and a chunk never holds messages of two
[test: test_pack_choose_extract.py::test_pack_writes_each_stream_in_chunks_of_its_own_in_order]:

1. `tracked_actors`: the one channel `TrackedActors.json` (the root's `TrackedActors/` folder), in (time, sequence)
   order;
2. `json`: every other topic that ends in `.json` (each sensor's `metadata.json`, `FrameCosts.json`, any other
   per-frame JSON), in (time, topic, sequence) order;
3. `other`: every other message (pictures, depth, points, events ...), in (time, topic, sequence) order.

A `.JSON` in capitals is in `other` [test: test_pack.py::test_an_upper_case_json_file_is_in_the_other_stream]. A
stream with no message is skipped. Why: an extract needs every TrackedActors file from the recording's start (it
stores changes only), and a small per-frame channel such as one sensor's metadata would otherwise share its chunks
with the pictures, so reading it would read nearly the whole file. A reader finds each stream's chunks through the
summary's chunk index (it names each chunk's channels and times), never by their place in the file
[test: test_pack_choose_extract.py::test_extract_finds_each_stream_s_chunks_anywhere].

### 2.4 Chunks, channels, attachments, Metadata records, header

- **Chunks** close at 16 MiB of uncompressed messages [test: test_pack.py::test_the_chunk_size_is_16_mib], compressed
  with zstd, or not at all with `--compression none` (for debugging) [test:
  test_pack.py::test_round_trip_and_the_checker_passes]. Every chunk stores a CRC of its bytes [read].
- **Channels** are registered in sorted topic order, so channel ids rise with the topic [test:
  test_pack_contract.py::test_each_channel_s_encoding_and_schema_follow_its_extension].
- **Attachments** come after the last chunk, sorted by name [test:
  test_pack.py::test_every_chunk_comes_before_the_attachments_and_the_metadata,
  test_pack_contract.py::test_attachments_carry_no_time_and_a_media_type_by_their_extension]. An attachment's name is
  the file's path inside the recording, with `/`; its log time and create time are 0; its media type is
  `application/json` for `.json`, `text/csv` for `.csv`, `image/png` for `.png` and `application/octet-stream` for
  anything else, the session marker included [test:
  test_pack_contract.py::test_attachments_carry_no_time_and_a_media_type_by_their_extension].
- **Metadata records** come after the attachments. MCAP Metadata maps text to text, so every value below is a string
  [test: test_pack.py::test_messages_carry_their_times_and_the_metadata_has_no_start_time]:
  - `rs-recording`: `layout` (`rs-recording/1`); `time_base` (the text `world time in nanoseconds (capture_end_ns);
    it restarts when a world loads`); `messages` and `attachments` (the counts, unstamped files among the
    attachments); `unstamped`; `frame_times` (`table`, or `inconsistent` when two messages of one frame number carry
    different times); and in a part only, `filter` (section 3).
  - then `rs-frames`, the **frame table**, unless `frame_times` is `inconsistent`: one key per frame number some
    message carries, as decimal text, mapped to that frame's time in nanoseconds, in rising frame order. It lets
    `extract` find a frame without reading the file. It is not a file of the recording: `unpack` never writes it
    [test: test_pack_choose_extract.py::test_the_table_holds_every_frame_a_message_carries_in_order,
    test_pack_choose_extract.py::test_two_times_for_one_frame_give_no_table].
- **Header:** an empty profile; the library field holds the layout name, `rs-recording/1` [test:
  test_pack_contract.py::test_the_header_names_the_layout_and_no_profile].
- **Summary:** written with every index mcap's writer offers (chunk, message, attachment and metadata indexes,
  statistics), and the data section carries a CRC [read].

### 2.5 Time

Every time in the file is the plugin's world time in nanoseconds. It restarts when a world loads, so two frames of one
file can carry the same time, or a later frame an earlier time [test:
test_pack_choose_extract.py::test_a_frame_stamped_before_an_earlier_one_is_found_by_its_number]. **No start time is
written**: the plugin writes none, and a file date would make two packs of one recording differ [test:
test_pack.py::test_messages_carry_their_times_and_the_metadata_has_no_start_time]. Nothing in the file depends on a
clock, a file date, a host name or a path outside the recording, so two packs of one recording, and of a plain copy of
it under another name, are byte-identical [test: test_pack.py::test_two_packs_are_identical,
test_pack.py::test_a_plain_copy_packs_identically], as long as both are written by the same versions of `mcap` and
`zstandard` (`uv.lock` pins them) [read].

### 2.6 Rebuilding the files without rsforge

A reader that is not rsforge rebuilds each file's path and bytes from the file alone. This script does it with
`mcap`'s Python reader and, for pictures, `mcap-ros2-support`'s ROS 2 decoder; any MCAP reader and any CDR decoder do
the same. Run as `python rebuild.py <file> <folder>`, it writes every file of the recording into `<folder>`
[test: test_pack_contract.py::test_the_page_s_rebuild_script_runs_as_printed, which runs this block as printed here;
run: on a copy of a stage recording, 0 files differ]:

```python
import os
import sys

from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

packed, out = sys.argv[1], sys.argv[2]
decoders, files = DecoderFactory(), {}
with open(packed, "rb") as f:
    reader = make_reader(f)
    for schema, channel, message in reader.iter_messages(log_time_order=False):
        folder, _, ext = channel.topic.rpartition(".")         # a topic is read back by its last dot
        name = f"{message.sequence:06d}.{ext}"
        data = message.data
        if schema is not None:                                 # a .png: the CompressedImage's data
            data = bytes(decoders.decoder_for(channel.message_encoding, schema)(message.data).data)
        files[f"{folder}/{name}" if folder else name] = data
    for attachment in reader.iter_attachments():               # every other file, under its own path
        files[attachment.name] = attachment.data
for rel, data in files.items():                                # trusts the names: unpack refuses one that leaves out
    path = os.path.join(out, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
```

## 3. A part: a file packed with choosing options, and what `extract` writes

`pack` and `extract` take six **choosing options**: `--actors`, `--exclude-actors`, `--sensors`, `--exclude-sensors`,
`--outputs`, `--exclude-outputs`. A sensor is a folder that directly holds `sensor_config.json`; its **host** is the
folder above it, named after the actor (the object in the scene, such as a vehicle or a mast) that carries the sensor,
which is why `--actors` and `--exclude-actors` choose hosts; an output is a folder directly in a sensor's folder. Each option takes comma-separated **terms**. A term is
one or more path parts joined by `/`, matched against the LAST parts of the host, of `<host>/<sensor>` or of
`<host>/<sensor>/<output>`, case-sensitive, with `*` (any run of characters) the only special character:
`--exclude-outputs raw` drops every output named `raw`, `--exclude-outputs LiDAR/raw` only that sensor's
[test: test_pack_choose_extract.py::test_a_bare_output_term_drops_that_output_of_every_sensor,
test_pack_choose_extract.py::test_a_path_output_term_drops_only_that_sensor_s_output,
test_pack_choose_extract.py::test_only_a_star_is_special, test_pack_choose_extract.py::test_matching_is_case_sensitive].
An exclude wins over an include; an empty include means everything
[test: test_pack_choose_extract.py::test_include_and_exclude_together_the_exclude_wins]. A kept sensor's `metadata/`
and its own files, and every file outside every sensor (`TrackedActors`, `FrameCosts`, the root's files), always come
along [test: test_pack_choose_extract.py::test_an_output_include_keeps_metadata_and_sensor_files,
test_pack_choose_extract.py::test_files_outside_every_sensor_always_come_along]. Excluding `metadata` is refused, so
`--exclude-outputs '*'` is refused too, and so is a term that matches nothing, so a typo never quietly makes a smaller file
[test: test_pack_choose_extract.py::test_excluding_metadata_is_refused,
test_pack_contract.py::test_excluding_every_output_is_refused,
test_pack_choose_extract.py::test_a_term_that_matches_nothing_is_refused].

A file packed with any term is a **part**, and says so [test:
test_pack_choose_extract.py::test_a_filtered_pack_round_trips_to_exactly_the_chosen_files]:

- its `rs-recording` record holds the key `filter`: a JSON object with the six option names as keys, each a list of
  its terms in the order given, written compact with sorted keys;
- it carries **no session marker**;
- its frame table holds the frames of its own messages [test:
  test_pack_choose_extract.py::test_a_filtered_pack_has_the_table_of_its_own_messages].

A whole pack has no `filter` key and carries the marker [test:
test_pack_choose_extract.py::test_a_whole_pack_has_no_filter_key_and_carries_the_marker]. `extract` writes no marker
either [test: test_pack_choose_extract.py::test_extract_a_time_range_ends_inclusive].

**Why no marker.** The marker tells the plugin "this folder is a recording I made"; the marker file's own text says
`start_recording(fresh=true) deletes a folder only when it carries this file` [read: the file]. A folder unpacked
from a part, or written by `extract`, holds less than the recording, and must never be taken for a whole recording,
neither by the plugin nor by `pack --delete-source`, which refuses a folder without a marker
[test: test_pack_delete.py::test_refused_without_a_session_marker].

## 4. The layout `rs-analysis/1`

It follows section 2, with these differences [test: test_pack_analysis.py::test_round_trip_and_the_checker_passes]:

- **Only `<recording>/analysis_output` is read**, every file of it, a folder named `analysis_output` inside it
  included; every path in the file, and every topic's folder, is relative to it [test:
  test_pack_analysis.py::test_pack_analysis_changes_nothing_and_reads_nothing_outside_the_folder,
  test_pack_analysis.py::test_a_folder_named_analysis_output_inside_it_is_packed_too].
- **Where the time comes from.** A file is a message when its name is a per-frame name (2.1), its own folder holds a
  `_frame_manifest.json` (the frame manifest rsforge's lanes write, `lane-output.md` §2) that reads, exactly one row
  of it lists the file's name in `files`, and that row's `capture_end_ns` is a time (for a `.png`, one whose seconds
  fit the stamp). Its time is that row's `capture_end_ns` [test:
  test_pack_analysis.py::test_a_row_that_lists_two_files_stamps_both,
  test_pack_analysis.py::test_a_file_two_rows_list_is_an_attachment,
  test_pack_analysis.py::test_a_row_whose_time_is_not_a_time_gives_no_time]. A manifest that does not read, has no
  `frames` list, or holds a row that is not an object whose `files` is a list of names gives no time to any file of
  its folder [test: test_pack_analysis.py::test_a_broken_manifest_gives_no_time_to_any_file_of_its_folder].
- **The sequence is the number in the file NAME, never the row's `frame_number`.** They differ: a LiDAR lane's
  `sweeps/000000.png` is listed under frame 1 [test:
  test_pack_analysis.py::test_the_sequence_is_the_file_s_number_and_the_time_is_the_row_s].
- Every other file is an attachment, each manifest included; one whose name looks like a frame's is counted as
  unstamped [test: test_pack_analysis.py::test_a_frame_named_file_in_no_row_is_an_attachment_never_stamped_from_a_neighbour].
- **Two streams**, `json` then `other`; there is no TrackedActors stream: a `TrackedActors.json` topic there is an
  ordinary JSON one [test: test_pack_analysis.py::test_json_topics_lie_in_chunks_of_their_own_before_the_others,
  test_pack_analysis.py::test_there_is_no_trackedactors_stream].
- **One Metadata record**, `rs-analysis`, with exactly `layout` (`rs-analysis/1`), `time_base` (a text saying the
  times are the recording's world time, taken from the manifests' rows), `messages`, `attachments` and `unstamped`. No frame table, no `filter`. The header's
  library is `rs-analysis/1` [test: test_pack_analysis.py::test_the_metadata_and_the_header_name_the_analysis_layout].
- **No session marker**, in any spelling, at any depth: `pack-analysis` refuses a folder that holds one, `unpack`
  refuses a file that carries one, and the checker reports one (a folder that holds a marker may be deleted as a
  recording) [test: test_pack_analysis.py::test_a_marker_in_the_analysis_folder_is_refused,
  test_pack_analysis.py::test_unpack_refuses_an_analysis_file_that_carries_a_marker,
  test_pack_analysis.py::test_the_checker_reports_a_marker].

## 5. The commands

Every command prints one JSON report on standard output and exits 0 when it did what it promises. A **refusal**
prints `refused: <reason>` on standard error, nothing on standard output, and exits 1
[test: test_pack.py::test_cli_refusal_exits_1, test_pack_analysis.py::test_the_refusals_exit_1_without_a_traceback,
test_pack.py::test_a_damaged_chunk_length_is_refused_without_a_traceback, test_pack_recover.py::test_cli_unpack_recover,
test_pack_choose_extract.py::test_cli_extract]. A wrong command line (an unknown option, a missing argument, a frame
number that is not a number) exits 2 with a usage line [test: test_pack_contract.py::test_a_usage_error_exits_2]. An
error of the disk while `unpack`, `--recover` or `extract` writes a folder (a full disk) is not caught: Python prints
its traceback and exits 1 [read].

The keys listed for each report below are all the keys it has [test:
test_pack_contract.py::test_the_report_keys_a_script_may_rely_on].

### 5.1 `rsforge pack <recording> [-o FILE] [--compression zstd|none] [--verify] [choosing options] [--dry-run] [--delete-source]`

**Promises.** Writes `<recording>.mcap` beside the folder (or `-o FILE`) [test:
test_pack.py::test_default_output_is_beside_the_folder]. The recording is the folder the system opens for the
argument as given (links are followed before `..`) [test:
test_pack_delete.py::test_the_recording_is_the_folder_the_system_resolves]. Without `--delete-source` nothing in the
recording is changed [test: test_pack.py::test_pack_changes_nothing_in_the_recording]. The file is written to
`<FILE>.partial` and renamed to `<FILE>` only when complete, and with `--verify` only after the check (section 6)
passed and the file's `filter` equals the terms of this call [test:
test_pack.py::test_verify_refuses_a_bad_file_and_leaves_it_partial,
test_pack_choose_extract.py::test_verify_refuses_a_filter_other_than_the_terms_asked_for]. Analysis folders at any
depth are left out and counted (section 6). `--dry-run` reports what would go in and what would be left out, per
sensor and output, and writes nothing [test: test_pack_choose_extract.py::test_pack_dry_run_writes_nothing].

**Refusals, and what is left on disk.** Refused before anything is written, leaving nothing [test:
test_pack_contract.py::test_pack_refuses_what_is_not_a_folder_and_a_folder_with_no_file,
test_pack_delete.py::test_an_empty_recording_argument_is_refused, test_pack.py::test_an_existing_output_is_refused,
test_pack_delete.py::test_a_stale_plain_partial_is_refused_and_left_as_it_was,
test_pack.py::test_an_output_inside_the_recording_is_refused,
test_pack_analysis.py::test_an_output_through_a_link_to_the_recording_is_refused (the same function),
test_pack_analysis.py::test_an_output_folder_that_does_not_exist_is_a_plain_refusal,
test_pack_analysis.py::test_an_output_folder_that_cannot_be_written_is_a_plain_refusal (POSIX only),
test_pack.py::test_a_link_inside_the_recording_is_refused, test_pack.py::test_a_junction_is_refused_without_is_junction,
test_pack.py::test_a_name_holding_a_star_is_refused_by_pack (POSIX only),
test_pack_choose_extract.py::test_pack_refuses_bad_terms_before_writing,
test_pack_choose_extract.py::test_terms_that_leave_no_file_are_refused,
test_pack.py::test_verify_without_the_decoder_is_refused_before_anything_is_written,
test_pack.py::test_a_file_whose_record_could_exceed_the_reader_s_limit_is_refused]: an empty argument (an unset shell
variable would name the current folder); a recording that is not a folder or holds no file; an output that exists, or
whose `.partial` exists (of any kind; it is left as it was); an output inside the recording, links and `..` resolved;
an output folder that does not exist or cannot be written; a link of any kind inside the recording (a Windows
**junction**, a link to a folder that Windows reports apart from other links, included); anything that is neither a file
nor a folder, such as a named pipe [test: test_pack_contract.py::test_what_is_neither_a_file_nor_a_folder_is_refused]; a name holding `*`, a name that is not UTF-8 [read], a folder that cannot be listed; a
refused choosing term, or terms that leave no file; `--verify` when the checker's decoder `mcap-ros2-support` cannot be
imported; a file whose MCAP record could exceed the reader's record limit (section 7). `--dry-run` is refused too when
the output exists [test: test_pack_contract.py::test_a_dry_run_is_refused_when_the_output_exists].

Refused while or after writing:

- a file that cannot be read, a full disk, or a flush that fails: the `.partial` file is removed [test:
  test_pack_analysis.py::test_an_input_that_cannot_be_read_is_a_plain_refusal (POSIX only),
  test_pack_delete.py::test_a_full_disk_while_writing_is_a_plain_refusal,
  test_pack_delete.py::test_a_failed_flush_of_the_written_file_is_a_plain_refusal];
- a failed check, a `filter` other than the terms asked for, or the check unable to read the recording (a file
  vanished): the `.partial` file is LEFT, and named [test: test_pack.py::test_verify_refuses_a_bad_file_and_leaves_it_partial,
  test_pack_choose_extract.py::test_verify_refuses_a_filter_other_than_the_terms_asked_for,
  test_pack_delete.py::test_a_file_vanishing_during_the_check_is_a_plain_refusal];
- the final rename refused: it is retried while refused for want of permission (section 7), then the `.partial` file
  is left and named. An output that appears while the file is written is looked for before every try of the rename,
  and the run is then refused and the output left as it is [test: test_pack.py::test_another_error_of_the_rename_is_not_retried,
  test_pack.py::test_a_target_that_appears_during_the_retries_is_never_replaced]. Between that look and the rename,
  Windows' rename refuses an existing target, while on POSIX the rename replaces a file made in that instant [read].

A run stopped from outside (Ctrl-C, a killed process) may leave `<FILE>.partial`; the next run refuses until it is
deleted [read].

**Report.** `file`, `messages`, `attachments` (unstamped files included), `unstamped`, `left_out` (files in analysis
folders), `empty_folders` (folders with no entry, analysis folders aside: the file does not carry them), `bytes` (the
file's size), `frame_times` (`table` or `inconsistent`), `frames` (how many frame numbers the frame table holds),
`rename_retries`; `inconsistent_frame` (the lowest frame number with two times) only when inconsistent; `verified`
with `--verify`; `filter` and `filtered_out` (files the terms and the marker rule left out) for a part. A dry run
reports instead `dry_run`, `file`, `filter` (null without terms), `in` and `out` (`{sensor: {output: [files,
bytes]}}`, files outside every sensor under `(outside)` by folder), `files_in`, `bytes_in`, `left_out`,
`empty_folders`, `too_large` (each file a pack would refuse: `file`, `bytes`, `as`) and `record_limit`. With
`--delete-source`, see 5.5.

### 5.2 `rsforge unpack <file> <folder>`

**Promises.** Gives back the whole recording a file of layout `rs-recording/1` holds, every file byte for byte, into a
new or empty folder [test: test_pack.py::test_round_trip_and_the_checker_passes]; or, told from the file and never
from its name, the whole analysis folder of a file of layout `rs-analysis/1` [test:
test_pack_analysis.py::test_unpack_tells_the_layout_from_the_file_not_its_name]. The session marker is written LAST,
only when every other file is written and every check passed, so for a file this tool wrote (one marker) a folder
left by a refusal never looks like a whole recording [test: test_pack.py::test_unpack_writes_the_marker_last,
test_pack.py::test_a_refusal_after_files_were_written_leaves_no_marker]. Only the first `.rs_session` is held back: a
file made by hand that carries it twice gets its second copy written in its place in the order, and the refusal that
follows (two files of one name) leaves that marker in the folder [read]. Before anything is written it checks both
magics and the footer, the summary's CRC, what the summary's indexes point at (each chunk's and attachment's own
opcode and length, each attachment's CRC) and the counts; each chunk's CRC is checked as it is read [test:
test_pack.py::test_a_bit_flipped_in_the_summary_is_refused, test_pack.py::test_a_cut_off_file_is_refused,
test_pack.py::test_a_damaged_attachment_length_is_refused_before_writing,
test_pack.py::test_counts_that_disagree_with_the_summary_are_refused_before_writing]. It does NOT check the data
section's CRC, which would read the whole file twice; `pack --verify` does [read].

**Refusals, and what is left on disk.** Refused before anything is written, leaving nothing: a folder that is not
empty; a file that cannot be opened, is cut off, has trailing bytes, has no summary or is damaged; another layout; a
`filter` this layout does not write; a session marker under another spelling (`.RS_SESSION`, `.rs_session.` ...), or
any marker in a part; a topic that does not parse as `<folder>.<ext>`, or a channel whose encoding or schema
disagrees with its extension; a Metadata record this layout does not write [test:
test_pack.py::test_unpack_refuses_a_folder_that_is_not_empty, test_pack.py::test_trailing_bytes_are_refused,
test_pack.py::test_a_file_without_a_summary_is_refused, test_pack.py::test_unpack_refuses_an_unknown_layout,
test_pack_choose_extract.py::test_a_filter_this_layout_does_not_write_is_refused_and_reported,
test_pack_choose_extract.py::test_a_marker_under_another_spelling_is_refused (POSIX only),
test_pack_choose_extract.py::test_a_part_carrying_the_marker_is_refused_by_unpack,
test_pack.py::test_a_foreign_topic_is_refused_and_reported,
test_pack.py::test_a_picture_topic_on_a_bare_channel_is_refused_and_reported,
test_pack_choose_extract.py::test_an_unknown_metadata_record_is_refused]. Refused part-way through a recording (a
damaged chunk, a path that would leave the folder, two files of one name or of names that differ only by case on a
file system that ignores case): the files written so far stay in the folder, WITHOUT the session marker, and the
refusal says how many [test: test_pack.py::test_an_impossible_length_inside_a_chunk_is_a_refusal,
test_pack.py::test_unpack_refuses_a_path_that_leaves_the_folder,
test_pack_contract.py::test_two_files_of_one_name_are_refused_by_unpack]. An analysis folder is written into
`<folder>.partial` and renamed into place only when every file is written; any refusal or error, an interrupt included,
removes it, so nothing is left [test: test_pack_analysis.py::test_unpack_of_a_damaged_analysis_file_leaves_nothing,
test_pack_analysis.py::test_unpack_of_an_analysis_file_interrupted_leaves_nothing]; an existing `<folder>.partial` is
refused [test: test_pack_analysis.py::test_unpack_of_an_analysis_file_refuses_an_existing_partial].

**Report.** `files`, `messages`, `attachments`; for a part also `part` (true) and `filter` (its terms); for an analysis
file also `layout` (`rs-analysis/1`) and `rename_retries`.

### 5.3 `rsforge unpack <file> <folder> --recover`

**Promises.** Reads a file of layout `rs-recording/1` that was cut off (a copy that stopped, a full disk, a crash) or
damaged, record by record from its first byte, without its summary or footer, and gives back every whole file before
the first record that is cut off or fails a check [test: test_pack_recover.py::test_a_cut_at_every_byte_length]. A
chunk is given back only whole and only when its CRC matches; a chunk that stores no CRC stops the reading [test:
test_pack_recover.py::test_a_cut_inside_a_chunk_gives_back_nothing_of_it,
test_pack_recover.py::test_a_flipped_byte_in_a_chunk, test_pack_recover.py::test_a_chunk_that_stores_no_crc_stops_the_reading].
So a cut loses every file of the chunk it falls in. It NEVER writes the session marker, even from a whole file: a
recovered folder is not proven to be a whole recording [test:
test_pack_recover.py::test_a_whole_file_gives_back_everything_but_the_marker]. By the stream order (2.3): a cut
inside the `tracked_actors` stream gives TrackedActors files only; a cut inside the `json` stream gives every
TrackedActors file and no file of the `other` stream; a cut anywhere in the messages gives no attachment at all (no
`sensor_config.json`, no whole-recording file) [test:
test_pack_recover.py::test_a_cut_in_the_trackedactors_chunks_gives_trackedactors_only,
test_pack_recover.py::test_a_cut_in_the_message_chunks_gives_every_trackedactors_file_and_no_attachment,
test_pack_recover.py::test_a_cut_in_each_stream_says_what_it_left]. A chunk that is cut off cannot be read to tell its
stream, so the report says every place the stop may lie (`stop_in`). Files are written into `<folder>.partial`, which
is renamed to `<folder>` when done [test: test_pack_recover.py::test_files_are_written_into_the_partial_folder].

**Refusals, and what is left on disk.** Refused before anything is written: a folder that is not empty, or an existing
`<folder>.partial`; a file that does not start with the MCAP magic and a whole header whose library is `rs-recording/1`
(an analysis file is refused so); a file with no whole record beyond its header, or that gives back no file [test:
test_pack_recover.py::test_a_folder_that_is_not_empty_is_refused, test_pack_recover.py::test_an_existing_partial_folder_is_refused,
test_pack_recover.py::test_a_foreign_header_is_refused, test_pack_analysis.py::test_recover_refuses_an_analysis_file,
test_pack_recover.py::test_a_header_alone_is_refused]. Refused part-way, when the file is foreign rather than damaged (a
name that would leave the folder, a foreign topic or schema, a message on a channel the file has not defined, a marker
under another spelling): the files written so far are left in `<folder>.partial`, and the refusal names it [test:
test_pack_recover.py::test_a_name_that_would_leave_the_folder_stops_with_a_refusal,
test_pack_recover.py::test_a_foreign_topic_stops_with_a_refusal]. A failed final rename leaves `<folder>.partial` [test:
test_pack.py::test_a_rename_refused_until_the_time_is_up_is_a_plain_refusal].

**Report.** `file`, `folder`, `file_bytes`; `stopped` (`offset`, `reason`, `detail`); `everything_but_the_marker`;
`files`, `messages`, `attachments`; `marker_left_out`; `reached` (`attachments`, `rs_recording`, `data_end`); `stated`
(the counts the `rs-recording` record states, null when not reached); `complete` (the counts read equal those stated;
for a part, complete for that part; null when not reached); `part`; `filter`; `channels` (per topic: `frames`, `first`,
`last`); `last_whole_stream`; `stop_in`; `streams` (per stream: `messages`, `whole`, `last_frame`, `last_time_ns`,
`last_time_s`); `last_time_group` (null when no message came back; else `stream`, `time_ns`, `time_s`, `frames`,
`last_topic`, `whole`, `in_order`, `has`, `may_be_cut`, `not_at_this_time`, `may_miss_unseen_channels`, and
`order_problem` when not in order); `rename_retries`; `notes` (the same in words). The meaning of each `reason`:
`RECOVER_STOPS` in `pack.py`.

### 5.4 `rsforge extract <file> <folder> [--start-s S] [--end-s S] [--start-frame N] [--end-frame N] [choosing options] [--dry-run]`

Seconds and frames are not given together.

**Promises.** Writes the chosen sensors of a file of layout `rs-recording/1` (whole or a part) inside a range into a
new or empty folder that rsforge's lanes read [test: test_pack_choose_extract.py::test_extract_chooses_sensors_and_outputs].
The range is EITHER in seconds of the file's own time (`capture_end_ns` / 10^9, world time), each end inclusive and
optional, read exactly as decimal text [test: test_pack_choose_extract.py::test_extract_a_time_range_ends_inclusive,
test_pack_choose_extract.py::test_one_nanosecond_inside_each_end_drops_that_end]; OR in frame numbers, each end
inclusive and optional, a file kept by its frame NUMBER and found through the frame table [test:
test_pack_choose_extract.py::test_extract_by_frame_equals_the_same_time_range,
test_pack_choose_extract.py::test_two_frames_at_one_time_a_frame_range_takes_only_its_frames]. What comes out:

- per-frame files of the chosen sensors and outputs in the range, with their `metadata/` frames;
- `TrackedActors/` from the recording's START to the range's end (it stores changes only, so a cut start would place
  objects wrongly); `FrameCosts/` and every other per-frame file outside the sensors cut to the range;
- the chosen sensors' own files and every file outside the sensors WHOLE, listed in `whole_not_cut_to_the_range`;
- never the session marker.

[test: test_pack_choose_extract.py::test_extract_a_time_range_ends_inclusive]. It reads the summary, the chosen
attachments, the TrackedActors chunks up to the range's end and the chunks that hold a chosen message in the range;
an extract of JSON outputs only (`--outputs metadata`) then reads no chunk of the `other` stream [test:
test_pack_choose_extract.py::test_an_extract_of_json_outputs_reads_no_chunk_of_the_other_stream,
test_pack_choose_extract.py::test_a_damaged_chunk_out_of_range_is_not_read]. The exception: with a frame range whose
frames the TrackedActors stream does not all hold (a recording without TrackedActors, or frames it lacks), it reads
every chunk in the range's time window, every stream's, to find each frame of the table there [read]. A frame range checks the frame table
against the messages it reads: a table that disagrees is refused [test:
test_pack_choose_extract.py::test_a_table_that_lies_is_refused]. Written into `<folder>.partial` and renamed to
`<folder>` only when everything is written [test: test_pack_choose_extract.py::test_a_whole_extract_is_renamed_into_an_empty_target].
`--dry-run` reads and reports, and makes neither folder [test: test_pack_choose_extract.py::test_a_dry_run_makes_neither_folder].

**Refusals, and what is left on disk.** Refused before anything is written: seconds and frames together; a range that
is not a time or starts after it ends; a frame range in a file without a frame table (`frame_times` `inconsistent`:
give seconds), or outside the table; a folder that is not empty, or an existing `<folder>.partial`; the refusals of
`unpack` above (cut off, damaged, another layout, an analysis file, a foreign topic or schema, a marker under another
spelling or in a part); a refused choosing term (resolved against what the file holds); and no frame of any chosen
sensor in the range. It refuses ONLY when nothing at all matches: a sensor with no frame in the range is reported with
0 [test: test_pack_choose_extract.py::test_frames_and_seconds_together_are_refused,
test_pack_choose_extract.py::test_a_range_that_is_no_range_is_refused,
test_pack_choose_extract.py::test_two_times_for_one_frame_give_no_table,
test_pack_choose_extract.py::test_a_frame_range_outside_the_table_is_refused,
test_pack_choose_extract.py::test_a_folder_that_is_not_empty_is_refused,
test_pack_choose_extract.py::test_an_existing_partial_folder_is_refused,
test_pack_analysis.py::test_extract_refuses_an_analysis_file,
test_pack_choose_extract.py::test_extract_refuses_a_term_that_matches_nothing_in_the_file,
test_pack_choose_extract.py::test_nothing_in_the_range_is_refused_and_nothing_written]. A refusal after the first file
was written (a damaged chunk, for instance) leaves the files written so far in `<folder>.partial`, and the refusal
names it [test:
test_pack_choose_extract.py::test_a_refusal_part_way_leaves_only_the_partial_folder].

**Report.** `file_time_s` (the file's first and last message time); `range_s` (with a frame range, the table's
window); `range_frames` (null for seconds); `came_out` (`frames` and `times_s`: first and last of the files cut to the
range); `frames` (per chosen sensor, how many frames came out, zero included); `per_sensor` (per chosen sensor,
`frames` and `times_s`, first and last, null for none); `out` (`{sensor: {output: [files, bytes]}}`);
`whole_not_cut_to_the_range`; `left_out` (`topics` with their message counts in the whole file, and `attachments`, the
terms dropped; the marker always); `files`; `bytes`; `dry_run`; `rename_retries`; for a part also `part` (its terms).
Seconds are written as text with nine decimals, exactly.

### 5.5 `rsforge pack <recording> --delete-source`

**What it is safe against, first.** It is safe against accidents and against other programs working normally: the
**engine** (the Unreal Engine game or editor that records) still writing (a file that changed stops the delete; a file
that appeared stays), a viewer or a virus scanner holding a file open, a copy or sync tool replacing files (a replaced
file stops the delete), a link or a junction inside the recording (refused, or the delete stops) [test:
test_pack_delete.py::test_a_file_changed_after_the_check_stops_the_delete_there,
test_pack_delete.py::test_a_file_added_after_the_check_stays_with_its_folders,
test_pack.py::test_a_link_inside_the_recording_is_refused,
test_pack_delete.py::test_a_folder_that_became_a_link_stops_the_delete]. A file held open behaves per system: under
Windows it stops the delete (held without delete sharing, it cannot be deleted; held with it, its name goes only when
the other program closes it, and the run stops there) [test:
test_pack_delete.py::test_a_file_held_open_by_another_process_stops_the_run (Windows only),
test_pack_delete.py::test_a_file_held_open_with_delete_sharing_stops_the_run_and_is_counted_once (Windows only)]; on
POSIX it is deleted and the run goes on, while the program that holds it keeps what it has open [read: POSIX deletes a
name, not an open file]. It is **NOT a defence against a program that deliberately rearranges the recording at chosen
instants.** The main known case: a program that swaps a folder of the recording for a stand-in folder with files of the
same names while the file is packed and checked, and swaps it back before the delete, gets the stand-in packed and the
real files deleted. Such a program could as well delete the recording itself [read]. The other known gaps, smaller and
each per system, are listed in section 7.

**There is no undo.** Once it ran, the packed file is the only copy of what it deleted.

**Its rules, in order** [read: the module docstring of `pack_delete.py`; each rule's test is named]:

1. Refused before anything is written, deleting nothing: with any choosing option (a part must never delete the
   whole); with `--dry-run`; when the recording argument is itself a link or a junction, however spelled; when the
   recording holds no session marker; on POSIX when the recording folder's parent cannot be opened, or the system
   lacks the calls the delete needs; and every refusal of 5.1 [test:
   test_pack_delete.py::test_refused_with_any_choosing_option, test_pack_delete.py::test_refused_with_a_dry_run,
   test_pack_delete.py::test_a_recording_argument_that_is_a_link_is_refused_however_spelled,
   test_pack_delete.py::test_refused_when_the_recording_is_a_junction_without_is_junction,
   test_pack_delete.py::test_refused_without_a_session_marker,
   test_pack_delete.py::test_a_parent_that_cannot_be_opened_is_refused_before_anything_is_written (POSIX only),
   test_pack_delete.py::test_a_system_without_the_calls_is_refused_before_anything_is_written (POSIX only)]. Every
   file the walk found, and every folder above one, is looked at and noted: size, modification time, file id, device,
   and on POSIX the change time; a file that changed size or became a link since the walk is refused [test:
   test_pack_delete.py::test_prepare_refuses_a_file_that_changed_size_after_the_walk,
   test_pack_delete.py::test_prepare_refuses_a_file_that_became_a_link_after_the_walk].
2. The file is written and ALWAYS checked, as with `--verify`; its data is flushed to the device and it is renamed into
   place. A failed check, a refused rename or any error up to here deletes nothing [test:
   test_pack_delete.py::test_the_check_runs_without_verify_and_a_failed_check_deletes_nothing,
   test_pack_delete.py::test_a_refused_rename_deletes_nothing,
   test_pack_delete.py::test_the_file_and_its_folder_are_flushed_before_the_first_delete].
3. The file under its final name must be the file written and checked (not a link, not another file), and the files
   the check proved it carries must be exactly the files of the walk; else nothing is deleted [test:
   test_pack_delete.py::test_the_final_name_must_be_the_file_written_and_checked,
   test_pack_delete.py::test_a_proven_list_that_is_not_the_walk_deletes_nothing].
4. Then exactly those files are deleted, one by one, the **session marker first** (a folder that lost some frames must
   never be taken for a whole recording); on POSIX its folder is flushed to the device before any other file goes
   (Windows has no call that flushes a folder) [test:
   test_pack_delete.py::test_the_marker_goes_first_even_where_a_name_sorts_before_it,
   test_pack_delete.py::test_the_file_and_its_folder_are_flushed_before_the_first_delete]. Each file, and each folder
   above it, is looked at again just before it goes: anything that differs from step 1, a link, or anything that is
   not a plain file STOPS the delete there; that file and every later one stay [test:
   test_pack_delete.py::test_a_file_changed_after_the_check_stops_the_delete_there,
   test_pack_delete.py::test_each_identity_mismatch_stops_the_run,
   test_pack_delete.py::test_a_file_written_again_with_its_time_put_back_stops_the_delete (POSIX only)]. A file
   already gone is counted, not an error [test: test_pack_delete.py::test_a_file_already_gone_is_counted_not_an_error].
   A file that cannot be deleted (on Windows held open, read-only; anywhere no permission) stops it too: no retry, no
   change of permissions [test: test_pack_delete.py::test_a_file_that_cannot_be_deleted_stops_and_exits_1,
   test_pack_delete.py::test_a_folder_without_write_permission_stops_and_the_file_stays (POSIX only),
   test_pack_delete.py::test_a_read_only_file_stops_the_run_and_keeps_its_attribute (Windows only)].
5. After the files, each folder that held a deleted file is removed only when it is empty, deepest first, by a call
   that cannot remove a folder with content; the recording folder too, when it ends up empty. After a stop no folder
   is removed [test: test_pack_delete.py::test_a_whole_run_deletes_every_packed_file_and_the_folder,
   test_pack_delete.py::test_an_emptied_folder_swapped_before_its_removal_stops_and_stays,
   test_pack_delete.py::test_a_file_that_cannot_be_deleted_stops_and_exits_1].

**How it deletes.** The object looked at is the object deleted: no delete names a path that the system resolves again
from the top [test: test_pack_delete.py::test_the_delete_module_removes_only_single_files_and_empty_folders]. On POSIX
the recording folder's parent is opened once, the recording folder relative to it and every folder below relative to
its parent, each without following a link and each compared with step 1 as it is opened; a file is looked at and
deleted relative to its open folder [test:
test_pack_delete.py::test_a_folder_above_swapped_for_a_link_after_the_look_deletes_nothing_outside,
test_pack_delete.py::test_the_recording_folder_swapped_for_a_link_after_the_look_deletes_nothing_outside]. On Windows
each file and each emptied folder is opened itself without following a link, compared through that open handle, and
deleted through it [test: test_pack_delete.py::test_the_handle_says_what_lstat_said_for_hundreds_of_real_files_and_folders
(Windows only), test_pack_delete.py::test_the_name_goes_at_the_close_not_at_the_mark (Windows only)].

**Never deleted:** every `analysis_output` folder at any depth and all it holds; a folder that was empty before the
pack; any file that was not there at the walk, except, on POSIX, one another program moves under a packed name in the
instant between the last look and the delete (section 7); the packed file [test:
test_pack_delete.py::test_analysis_folders_at_the_top_and_deeper_stay_whole,
test_pack_delete.py::test_a_folder_that_was_empty_stays,
test_pack_delete.py::test_a_file_added_after_the_check_stays_with_its_folders,
test_pack_delete.py::test_a_file_changed_after_the_check_stops_the_delete_there]. The names it deletes come only from
the walk of the recording folder, never from the packed file [test:
test_pack_delete.py::test_a_name_the_walk_could_not_produce_is_refused].

**After a stop.** The command prints the report on standard output, `stopped: <where and why>` on standard error, and
exits 1 [test: test_pack_delete.py::test_a_file_that_cannot_be_deleted_stops_and_exits_1]. The packed file is whole,
proven and in place. A second run under the SAME output name is refused before anything is written, as the packed
file exists. When the stop came AFTER the session marker was deleted, every second run is refused (no marker): what is
left is removed by hand. When the stop came BEFORE the marker went (it stopped at the marker itself), a run with
another `-o` packs the folder again, checks it and deletes it [test:
test_pack_contract.py::test_a_stop_before_the_marker_went_is_finished_only_under_another_name,
test_pack_delete.py::test_refused_without_a_session_marker]. The stop message says no second run can finish it in
both cases [test: test_pack_delete.py::test_a_stop_says_no_second_run_can_finish_it].

**Report.** The pack's report (5.1, with `verified`) plus `deleted_files`, `deleted_bytes`, `already_gone`, `kept` (what
remains, by kind: `analysis_folders`, `empty_folders` (empty before the pack), `appeared` (not there at the walk),
`not_deleted` (files of the pack left by a stop), `other_folders`, `unreadable_folders`) and `source_removed` (whether
this run removed the recording folder) [test:
test_pack_delete.py::test_source_removed_is_true_only_when_this_run_removed_the_folder]; after a stop also
`stopped_at` and `stopped_why`.

### 5.6 `rsforge pack-analysis <recording> [-o FILE] [--compression zstd|none] [--verify] [--replace]`

**Promises.** Writes `<recording>/analysis_output` (section 4) into `<recording>.analysis.mcap` beside the recording
(or `-o FILE`). Unlike `pack`, it takes the recording argument as written, `..` removed from the text, without asking
the system where a link leads: for `<link>/../Rec` it refuses where `pack` packs, and for an argument that is a link
its file lands beside the link, where `pack`'s lands beside the folder the link leads to [test:
test_pack_contract.py::test_pack_analysis_takes_its_argument_as_written_where_pack_resolves_it (POSIX only)]; nothing outside that folder is read and nothing in it is changed [test:
test_pack_analysis.py::test_the_default_output_is_beside_the_recording,
test_pack_analysis.py::test_pack_analysis_changes_nothing_and_reads_nothing_outside_the_folder]. The file is written to
`<FILE>.partial` and put in place only when whole (and checked, with `--verify`); ANY failure, an interrupt included,
removes the temporary file and leaves the target as it was [test:
test_pack_analysis.py::test_verify_that_fails_leaves_nothing,
test_pack_analysis.py::test_replace_that_fails_leaves_the_old_file_and_no_temporary_file]. Without `--replace` an
existing file is refused, and a file that appears while the new one is written is looked for before every try of
the rename and refused; between that look and the rename Windows refuses an existing target, while on POSIX the rename
replaces a file made in that instant [read] [test:
test_pack_analysis.py::test_an_existing_file_is_refused_without_replace,
test_pack_analysis.py::test_without_replace_a_target_that_appears_is_never_replaced]. `--replace` replaces only a file
that reads from its front as an analysis file of this packer (a cut-off one too), read again just before it is
replaced; a packed recording, any other file, a folder or a link is refused [test: test_pack_analysis.py::test_replace_replaces,
test_pack_analysis.py::test_replace_takes_a_cut_off_analysis_file, test_pack_analysis.py::test_replace_refuses_a_packed_recording,
test_pack_analysis.py::test_replace_refuses_any_other_file, test_pack_analysis.py::test_replace_refuses_a_target_that_is_not_a_file,
test_pack_analysis.py::test_replace_refuses_a_link_even_to_an_analysis_file,
test_pack_analysis.py::test_replace_reads_the_target_again_before_it_replaces_it].

**Refusals.** An empty argument; a recording that is not a folder; no `analysis_output` folder, or one that is a link;
a folder with no file, a link, a name holding `*` or not UTF-8, a session marker, a file or folder that cannot be read;
a file whose record could exceed the record limit; an output inside the recording (links and `..` resolved), whose
folder does not exist or cannot be written; an existing temporary file (it is kept); `--verify` without the decoder;
a failed check [test: test_pack_analysis.py::test_a_recording_that_does_not_exist_is_refused,
test_pack_analysis.py::test_a_recording_without_an_analysis_folder_is_refused,
test_pack_analysis.py::test_an_analysis_folder_that_is_a_link_is_refused,
test_pack_analysis.py::test_an_analysis_folder_without_a_file_is_refused,
test_pack_analysis.py::test_a_link_inside_the_analysis_folder_is_refused,
test_pack_analysis.py::test_a_name_holding_a_star_is_refused, test_pack_analysis.py::test_a_name_that_is_not_utf8_is_refused,
test_pack_analysis.py::test_a_marker_in_the_analysis_folder_is_refused,
test_pack_analysis.py::test_a_file_over_the_record_limit_is_refused,
test_pack_analysis.py::test_an_output_inside_the_recording_is_refused,
test_pack_analysis.py::test_an_output_through_a_link_to_the_recording_is_refused,
test_pack_analysis.py::test_a_temporary_file_that_exists_is_refused_and_kept].

**Report.** `file`, `bytes`, `messages`, `attachments` (unstamped files included), `unstamped`, `channels` (`{topic:
messages}`), `rename_retries`; `verified` with `--verify`; `replaced` (whether a file was replaced) with `--replace`.

## 6. What the check proves, and what it does not

The **check** (`pack --verify`, always run by `--delete-source`; `pack-analysis --verify` for an analysis file) reads
the written file back with code written apart from the packer, and decodes pictures with the third-party ROS 2 decoder
`mcap-ros2-support` [read]. It proves [test: test_pack.py::test_round_trip_and_the_checker_passes and the tests named]:

- every file of the folder it is compared with is carried exactly once with the same bytes (SHA-256), and nothing
  else is carried [test: test_pack.py::test_checker_fails_on_a_changed_byte,
  test_pack.py::test_checker_fails_on_a_missing_file, test_pack.py::test_checker_fails_on_an_extra_file,
  test_pack.py::test_checker_fails_on_a_file_carried_twice]; for a part, the folder minus exactly what its terms drop
  and minus the marker [test: test_pack_choose_extract.py::test_a_part_carrying_a_dropped_file_fails_the_check,
  test_pack_choose_extract.py::test_a_part_carrying_the_marker_fails_the_check];
- each message's log and publish time equal the time read again from the folder, and no file with a time is carried as
  an attachment [test: test_pack.py::test_checker_fails_on_a_wrong_time,
  test_pack.py::test_checker_fails_on_a_stamped_frame_carried_as_attachment];
- each picture's envelope: stamp, `format`, `frame_id` [test: test_pack.py::test_checker_fails_on_a_wrong_picture_stamp,
  test_pack_contract.py::test_the_check_refuses_a_picture_whose_format_or_frame_id_is_wrong];
- the order of section 2: chunks before attachments, attachments by name, no chunk holding two streams, the streams in
  their order and each in its own, channel ids in topic order [test:
  test_pack.py::test_checker_fails_on_a_chunk_after_an_attachment,
  test_pack.py::test_checker_fails_on_attachments_out_of_name_order,
  test_pack_choose_extract.py::test_the_checker_reports_a_shared_chunk,
  test_pack_choose_extract.py::test_the_checker_reports_a_stream_s_chunk_after_a_later_stream_s,
  test_pack_choose_extract.py::test_the_checker_reports_a_stream_out_of_its_order,
  test_pack.py::test_checker_fails_on_channels_out_of_topic_order];
- every CRC: each chunk's, each attachment's and the data section's; and the summary's, without which the file is
  refused, not checked [test: test_pack.py::test_a_damaged_attachment_is_refused_and_reported,
  test_pack.py::test_a_damaged_chunk_is_refused_and_reported, test_pack.py::test_checker_fails_on_a_damaged_metadata_record,
  test_pack.py::test_a_bit_flipped_in_the_summary_is_refused];
- the `rs-recording` record's `layout`, `time_base`, `messages` and `attachments`, the `filter` of a part, and the
  frame table against one derived again from the folder [test:
  test_pack_choose_extract.py::test_a_filter_this_layout_does_not_write_is_refused_and_reported,
  test_pack_choose_extract.py::test_the_checker_reports_a_wrong_table,
  test_pack_choose_extract.py::test_the_checker_reports_a_missing_table].

The check reports each finding as `[kind, path]`; the kinds are `bytes`, `missing`, `extra`, `twice`, `time`,
`picture`, `link`, `metadata`, `crc`, `chunk-order`, `shared-chunk`, `attachment-order`, `message-order`,
`channel-order`, `topic`, `filter` and `frames`, each explained in the docstring of `check_pack` [read].

What is NOT carried, or not seen by the check:

- **Analysis folders.** A recording's file never carries an `analysis_output` folder, at any depth. Only
  `<recording>/analysis_output` goes into the analysis file: an `analysis_output` deeper in the recording (such as
  `Host/Depth/analysis_output`) is carried by NEITHER file; `pack` counts it in `left_out` [test:
  test_pack.py::test_the_analysis_folder_is_left_out_and_counted,
  test_pack_contract.py::test_an_analysis_folder_deeper_in_the_recording_is_in_neither_file].
- **Empty folders** are not carried; `pack` counts them [test: test_pack.py::test_empty_folders_are_counted_and_change_no_byte].
- **A file's times and permissions** are not carried: `unpack` writes new files with the current time and the default
  permissions [test: test_pack.py::test_a_plain_copy_packs_identically,
  test_pack_contract.py::test_file_permissions_are_not_carried (POSIX only)].
- **The recording file's `unstamped` count** is not compared by the check [test:
  test_pack_contract.py::test_the_checker_does_not_compare_a_recording_file_s_unstamped_count].
- **The analysis check takes an analysis file's times from the analysis manifests only**, so a change to the
  recording's own metadata after the lanes ran is not seen by it [test:
  test_pack_contract.py::test_check_analysis_takes_its_times_from_the_manifests_only].
- **The choosing code is shared** by the packer and the check, so a bug in it is invisible to `--verify`; its tests
  compare with file lists written out by hand [read; test: test_pack_choose_extract.py::test_a_bare_output_term_drops_that_output_of_every_sensor].
  Likewise the picture's schema text is the packer's own: the decoder reads it from the file, so only the checks on the
  decoded fields stand against a wrong schema [read].
- A folder the check cannot list is passed over, so its files show as carried but not expected (`extra`); `pack`
  itself refuses such a folder before writing [read].
- `unpack` and `extract` do not check the data section's CRC; `extract` does not check the head of a chunk it does not
  read; and `mcap`'s reader skips the CRC of a chunk whose stored CRC is 0 (this layout's writer always stores one)
  [read].

## 7. Limits and things not promised

- **`--delete-source`** is safe against accidents and against other programs working normally (the engine still
  writing, a viewer or a virus scanner holding a file, a copy or sync tool replacing files, a link or a junction inside
  the recording; a held file stops the delete under Windows, and on POSIX is deleted while its holder keeps it open). It
  is NOT a defence against a program that deliberately rearranges the recording at chosen instants: a program that
  swaps a folder for a stand-in folder with files of the same names while the file is packed and checked, and swaps it
  back before the delete, gets the stand-in packed and the real files deleted. Such a program could as well delete the
  recording itself (5.5) [read]. What else remains of the instant between the last look and the delete [read; no test
  holds a race]:
  - POSIX: a file that another program puts under a packed name inside the same real folder between the look and the
    delete (a file never packed, moved in) is deleted in its place, as POSIX has no call that deletes an opened file;
    for the recording folder itself the same holds in its parent. The delete can no longer leave the recording's own
    folders.
  - Windows: no change time is compared (Python's `st_ctime` there is the creation time), so a file rewritten in place after the
    check with its modification time put back is deleted. A file is opened by its path, and a file with two names
    (hard links) is one file to the comparison: a program that swaps a folder above the file for a junction between
    the look and the open, behind which lies an outside hard link to the recording's own file, gets that OUTSIDE name
    deleted, while the file's bytes stay under the recording's name, which is counted deleted. A file another program
    holds open with delete sharing is only marked: its name goes when that program closes it, and the delete stops
    there, the file counted deleted [test: test_pack_delete.py::test_a_file_held_open_with_delete_sharing_stops_the_run_and_is_counted_once
    (Windows only)].
- **The record size limit.** `mcap`'s reader refuses any record longer than its `record_size_limit`, 4 GiB in
  `mcap` 1.6 [test: test_pack.py::test_the_record_limit_is_the_installed_reader_s]. `pack` and `pack-analysis` refuse,
  before anything is written, a file whose record could exceed it: as an attachment its exact record; as a message the
  chunk that could hold it with up to 16 MiB of other messages. `pack --dry-run` lists such files [test:
  test_pack.py::test_a_file_whose_record_could_exceed_the_reader_s_limit_is_refused,
  test_pack.py::test_a_dry_run_reports_what_the_record_limit_would_refuse].
- **Names.** A name holding `*` or not UTF-8 is refused (a topic never holds `*`; a general viewer draws no picture
  from such a topic) [test: test_pack.py::test_a_name_holding_a_star_is_refused_by_pack (POSIX only)]. Two names that
  differ only by case unpack to one name on a file system that ignores case, which `unpack` refuses [read].
- **Links and reparse points.** `pack` and `pack-analysis` refuse a link of any kind inside the folder (on Windows any
  reparse point, a junction included) [test: test_pack.py::test_a_link_inside_the_recording_is_refused,
  test_pack.py::test_a_junction_is_refused_without_is_junction].
- **The retried rename.** The last rename of a written file or folder (`pack`, `pack-analysis`, an analysis `unpack`,
  `--recover`, `extract`) is retried for up to 10 s while it is refused for want of permission, as Windows sometimes
  refuses it for a moment after the write; the cause is not known. The target is checked before every attempt and
  never replaced on Windows (except by `pack-analysis --replace`, whose purpose it is); on POSIX a target made between
  that check and the rename is still replaced [test:
  test_pack.py::test_a_rename_refused_twice_then_done_succeeds, test_pack.py::test_the_retry_lasts_its_window_and_no_longer;
  read for POSIX].
- **A general MCAP viewer** shows the `.png` messages as pictures (2.2); EXR, CSV, point and event files are carried
  bare, so a viewer lists them and cannot draw them [unverified: no viewer was run for this page].
- **A standard tool may warn about message order.** MCAP's specification sets no rule on the order of messages in a
  file, and indexed readers merge chunks in time order through the index; the `mcap` command-line tool's `doctor`
  warns about a message behind the latest time seen, which the streams of 2.3 make, and its `sort` rewrites a file in
  time order, undoing the streams [unverified: read in the tools' source, not run].
- **Memory.** Each command holds a whole file of the recording in memory at once (the packer reads each file whole;
  the check hashes each file read whole; `unpack` and `extract` hold an attachment whole and a chunk decompressed), so
  memory grows with the largest single file, plus up to one chunk [read; not measured].
- **A cut loses a chunk.** A file cut off inside a chunk gives back nothing of that chunk (5.3); with 16 MiB chunks a
  small recording may hold all its pictures in one chunk [test:
  test_pack_recover.py::test_a_cut_inside_a_chunk_gives_back_nothing_of_it; run: the six-sensor recording's file
  holds its whole `other` stream in one chunk, and a copy of it cut in that chunk gave back no picture].
- **No native reading.** rsforge's lanes read folders, not a packed file: unpack or extract first [read: no module
  outside `pack.py`, `pack_delete.py` and the command table imports `pack`]. The viewer `rsviewer` reads folders too
  [unverified: not read for this page].
- **Not run by anyone:** macOS; Windows Python 3.12 and 3.13; a recording at the root of a drive; FAT and exFAT file
  systems. The tests run on Linux with Python 3.12.

## 8. Stability

The layout names `rs-recording/1` and `rs-analysis/1` end in a version number. The code holds no rule for when that
number changes. What it holds: every reader compares the name exactly, and a reader that is not rsforge must do the
same, refusing a layout name it does not know. Where the code compares it today:

- `unpack` and `extract` refuse a recording file whose `rs-recording` record names another layout [test:
  test_pack.py::test_unpack_refuses_an_unknown_layout,
  test_pack_contract.py::test_extract_refuses_and_the_checker_reports_an_unknown_layout]; `unpack` refuses an analysis
  file whose `rs-analysis` record names another layout [test:
  test_pack_analysis.py::test_unpack_refuses_an_analysis_record_of_another_layout].
- `unpack --recover` refuses a file whose header's library is not `rs-recording/1` [test:
  test_pack_recover.py::test_a_foreign_header_is_refused].
- The recording check does not refuse another layout: it reports a `metadata` problem, so the check fails [test:
  test_pack_contract.py::test_extract_refuses_and_the_checker_reports_an_unknown_layout]. The analysis check reports a
  wrong header library or record the same way [test: test_pack_analysis.py::test_the_checker_fails_on_the_recording_s_header].
- **Where the code does not compare it:** `unpack`, `extract` and the recording check never read a recording file's
  header; a file whose header names another library and whose `rs-recording` record says `rs-recording/1` is unpacked,
  extracted and passes the check. Only `--recover` reads that header [test:
  test_pack_contract.py::test_only_recover_reads_a_recording_file_s_header]. A key in the `rs-recording` record that
  this page does not name is not refused by any reader [read].
- The Metadata records are compared by name: a recording file holds `rs-recording` alone or followed by `rs-frames`,
  an analysis file `rs-analysis` alone; any other set is refused by `unpack`, `extract` and the check [test:
  test_pack_choose_extract.py::test_an_unknown_metadata_record_is_refused,
  test_pack_analysis.py::test_the_recording_checker_refuses_an_analysis_file,
  test_pack_analysis.py::test_the_analysis_checker_refuses_a_recording_file].
