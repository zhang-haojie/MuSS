import os
import pandas as pd
from moviepy.editor import VideoFileClip

def get_video_duration(fp):
    try:
        clip = VideoFileClip(fp)
        duration = clip.duration
        clip.close()
        return duration
    except Exception as e:
        print(f"Failed to get duration for {fp}: {e}")
        return None

def main():
    base_dir = "/path/to/muss/Videos/videos"
    with open("missing_videoids.txt", "r") as f:
        lines = [line.strip() for line in f if line.strip()]
    
    data = []
    for rel_vid_path in lines:
        video_fp = os.path.join(base_dir, rel_vid_path+".mp4")
        if os.path.exists(video_fp):
            d = get_video_duration(video_fp)
            if d:
                data.append({"videoid": rel_vid_path, "duration": d})
                print(f"{rel_vid_path}: {d}")
            else:
                print(f"Failed: {video_fp}")
        else:
            print(f"Not exist: {video_fp}")

    df = pd.DataFrame(data)
    df.to_csv("miss_original.csv", index=False)

if __name__ == "__main__":
    main()