#!/usr/bin/env python3

import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

HOST = "192.168.3.11"
PORT = 554
USERNAME = "admin1"
PASSWORD = "Passw0rd"
CHANNEL = 16

START = datetime.strptime("2026-06-30 15:00:00", "%Y-%m-%d %H:%M:%S")
TOTAL_SECONDS = 4020

CHUNK_SECONDS = 250
PARALLEL_DOWNLOADS = 16

PARTS_DIR = Path("tvt_parts")
OUTPUT = Path("channel15_archive.mkv")


def download_chunk(index: int, start: datetime, duration: int) -> Path:
    output = PARTS_DIR / f"part_{index:04d}.mkv"

    username = quote(USERNAME, safe="")
    password = quote(PASSWORD, safe="")

    url = (
        f"rtsp://{username}:{password}@{HOST}:{PORT}/"
        f"chID={CHANNEL}"
        f"&date={start:%Y-%m-%d}"
        f"&time={start:%H:%M:%S}"
        f"&timelen={duration}"
        f"&streamType=sub"
        f"&action=playback"
    )

    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-rtsp_transport", "tcp",
        "-timeout", "15000000",
        "-i", url,
        "-map", "0:v:0",
        "-map", "0:a?",
        "-c", "copy",
        "-t", str(duration),
        "-avoid_negative_ts", "make_zero",
        "-y",
        str(output),
    ]

    print(f"Starting part {index}: {start} for {duration}s")
    subprocess.run(command, check=True)
    print(f"Completed part {index}")

    return output


def main() -> None:
    PARTS_DIR.mkdir(exist_ok=True)

    chunks = []
    offset = 0
    index = 0

    while offset < TOTAL_SECONDS:
        duration = min(CHUNK_SECONDS, TOTAL_SECONDS - offset)
        start = START + timedelta(seconds=offset)

        chunks.append((index, start, duration))

        offset += duration
        index += 1

    with ThreadPoolExecutor(max_workers=PARALLEL_DOWNLOADS) as executor:
        futures = [
            executor.submit(download_chunk, index, start, duration)
            for index, start, duration in chunks
        ]

        for future in as_completed(futures):
            future.result()

    concat_file = PARTS_DIR / "concat.txt"

    with concat_file.open("w", encoding="utf-8") as file:
        for index, _, _ in chunks:
            part = (PARTS_DIR / f"part_{index:04d}.mkv").resolve()
            escaped = str(part).replace("'", "'\\''")
            file.write(f"file '{escaped}'\n")

    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),
            "-c", "copy",
            "-y",
            str(OUTPUT),
        ],
        check=True,
    )

    print(f"Saved: {OUTPUT.resolve()}")


if __name__ == "__main__":
    main()