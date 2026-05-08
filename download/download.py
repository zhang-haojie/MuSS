import json
import os
import shutil
import subprocess
import sys
from os.path import basename, dirname, join as osj


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def normalize_csv_name(file_to_process):
    csv_name = basename(file_to_process.strip())
    if not csv_name:
        raise ValueError("CSV file name cannot be empty.")
    if not csv_name.endswith(".csv"):
        csv_name = f"{csv_name}.csv"
    return csv_name


def list_available_csvs(ids_dir):
    return sorted(
        file_name
        for file_name in os.listdir(ids_dir)
        if file_name.endswith(".csv")
    )


def youtube_download(base_dir, data_dir, file_to_process):
    ids_dir = osj(base_dir, "youtube-dl-dump")
    cookies_fp = osj(base_dir, "www.youtube.com_cookies.txt")
    ytdlp_conf = osj(base_dir, "youtube-dl.conf")
    archive_dir = osj(base_dir, "archive")
    video_dir = osj(data_dir, "videos")

    if shutil.which("yt-dlp") is None:
        raise RuntimeError("`yt-dlp` is not installed or not in PATH.")

    ensure_dir(video_dir)
    ensure_dir(archive_dir)

    csv_name = normalize_csv_name(file_to_process)
    upload_year = csv_name[:-4]
    id_fp = osj(ids_dir, csv_name)
    if not os.path.isfile(id_fp):
        available_csvs = ", ".join(list_available_csvs(ids_dir))
        raise FileNotFoundError(
            f"Year list not found: {id_fp}\nAvailable lists: {available_csvs}"
        )

    video_dir_year = osj(video_dir, upload_year)
    ensure_dir(video_dir_year)

    archive_fp = osj(archive_dir, f"archive{upload_year}.txt")
    output_fmt = osj(video_dir_year, "%(id)s.%(ext)s")
    cmd = [
        "yt-dlp",
        "--sleep-interval",
        "10",
        "--user-agent",
        (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36"
        ),
        "--config-location",
        ytdlp_conf,
        "--download-archive",
        archive_fp,
        "-o",
        output_fmt,
        "-a",
        id_fp,
    ]
    if os.path.isfile(cookies_fp):
        cmd.extend(["--cookies", cookies_fp])
    else:
        print(f"Cookie file not found, continuing without cookies: {cookies_fp}")

    print(f"Downloading {csv_name} to {video_dir_year}")
    subprocess.run(cmd, check=True)


def main():
    try:
        base_dir = dirname(os.path.abspath(__file__))
        config_fp = osj(base_dir, "config.json")
        with open(config_fp, "r", encoding="utf-8") as file_obj:
            config = json.load(file_obj)

        data_dir = config["data_dir"]
        if not os.path.isabs(data_dir):
            data_dir = os.path.abspath(osj(base_dir, data_dir))

        ensure_dir(data_dir)

        if len(sys.argv) > 1:
            file_to_process = sys.argv[1]
        else:
            file_to_process = input(
                "请输入要处理的 csv 文件名，例如 2018 或 2018.csv: "
            ).strip()

        youtube_download(base_dir, data_dir, file_to_process)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
