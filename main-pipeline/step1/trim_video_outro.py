import json
import os
from os.path import join as osj
import pandas as pd
import glob


def trim_video_outro(video_dir, video_ext='.mp4'):
    duration_data = pd.read_csv('./durations.csv').set_index('videoid')
    missing_videoids = []  # 记录未找到的 videoid

    tmp_fp = osj(video_dir, 'tmp' + video_ext)
    for root, subdir, files in os.walk(video_dir):
        for file in files:
            if file.endswith(video_ext) and file != 'tmp' + video_ext:
                videoid = file.split(video_ext)[0]

                if videoid not in duration_data.index:
                    year_dir = os.path.relpath(root, video_dir)
                    missing_videoids.append(os.path.join(year_dir, videoid))
                    print(f"Videoid not found: {videoid}")
                    continue

                video_fp = osj(root, file)
                new_duration = duration_data.loc[videoid]['duration'] - 1

                # create tmp for untrimmed
                os.system('cp {} {}'.format(video_fp, tmp_fp))
                cmd = 'ffmpeg -y -ss 0 -i {} -t {} -c copy {}'.format(tmp_fp, new_duration, video_fp)
                os.system(cmd)
                os.remove(tmp_fp)

    # 写入txt文件
    if missing_videoids:
        missing_path = osj('missing_videoids.txt')
        with open(missing_path, 'w') as f:
            for vid in missing_videoids:
                f.write(str(vid) + '\n')
        print(f"{len(missing_videoids)} videoids not found, written to {missing_path}")


def main():
    data_dir = "/path/to/muss/Videos/videos"
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    trim_video_outro(data_dir)


if __name__ == "__main__":
    main()
