# MuSS Raw Video Downloader

This directory provides a lightweight downloader for the organized YouTube video lists used by the MuSS data construction pipeline.

## Contents

- `download.py`: downloads videos for one year or one CSV list using `yt-dlp`.
- `download.sh`: batch launcher for all available yearly lists.
- `config.json`: output directory configuration.
- `youtube-dl.conf`: default `yt-dlp` options.
- `archive/`: yearly download archive files used to avoid duplicate downloads.
- `youtube-dl-dump/`: prepared video ID lists from `2011.csv` to `2020+.csv`.

## Requirements

Install these tools before running the downloader:

- `python3`
- `yt-dlp`
- `ffmpeg`

If you have YouTube cookies, place them in this directory as `www.youtube.com_cookies.txt`. The script automatically uses the file when it exists and continues without cookies otherwise.

## Usage

Download one year:

```bash
python3 download.py 2011
```

You can also pass a CSV filename explicitly:

```bash
python3 download.py 2020+.csv
```

Download all yearly lists:

```bash
bash download.sh
```

If no argument is provided, `download.py` prompts for a year or CSV filename.

## Output

By default, videos are saved under:

```text
data/videos/<year>/
```

To change the location, edit `data_dir` in `config.json`. Relative paths are resolved from this directory; absolute paths are also supported.

## Notes

- Download archives are stored as `archive/archive<year>.txt`.
- Video filenames follow `%(id)s.%(ext)s`.
- `youtube-dl.conf` limits the maximum resolution to 720p and prefers MP4 output.
