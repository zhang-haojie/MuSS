import os
import pandas as pd
from os.path import join as osj

def trim_specific_videos(video_dir, durations_csv, video_list_txt, video_ext='.mp4'):
    duration_data = pd.read_csv(durations_csv).set_index('videoid')
    missing_videoids = []

    with open(video_list_txt, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    tmp_fp = osj(video_dir, 'tmp' + video_ext)
    for rel_vid_path in lines:
        # videoid = rel_vid_path
        videoid = os.path.basename(rel_vid_path)
        video_fp = osj(video_dir, rel_vid_path + video_ext)
        if not os.path.exists(video_fp):
            print(f"{video_fp} does not exist, skipping.")
            continue
        if videoid not in duration_data.index:
            missing_videoids.append(rel_vid_path)
            print(f"{videoid} not found in {durations_csv}, skipping.")
            continue

        new_duration = duration_data.loc[videoid]['duration']
        # create tmp for untrimmed
        os.system('cp {} {}'.format(video_fp, tmp_fp))
        cmd = 'ffmpeg -y -ss 0 -i "{}" -t {} -c copy "{}"'.format(tmp_fp, new_duration, video_fp)
        os.system(cmd)
        os.remove(tmp_fp)
        print(f"Trimmed {video_fp} to {new_duration} seconds.")

    if missing_videoids:
        missing_path = osj('missing_videoids_twice.txt')
        with open(missing_path, 'w') as f:
            for vid in missing_videoids:
                f.write(str(vid) + '\n')
        print(f"{len(missing_videoids)} videoids not found, written to {missing_path}")


video_dir = "/path/to/muss/Videos/videos"
trim_specific_videos(
    video_dir,
    durations_csv="missing_durations.csv",
    video_list_txt="missing_videoids.txt",
    video_ext=".mp4"
)
