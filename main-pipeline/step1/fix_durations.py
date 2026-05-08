import os
import pandas as pd

base_dir = "path/to/muss/Videos/videos"

year_trim_map = {
    "2011": 30,
    "2012": 30,
    "2015": 29,
    "2016": 29,
    "2017": 29,
    "2018": 10,
    "2020": 10,
}

df = pd.read_csv("miss_original.csv")

def get_trimmed_duration(row):
    year = row["videoid"].split("/")[0]
    trim_sec = year_trim_map.get(year)
    if trim_sec is None:
        return None
    new_duration = row["duration"] - trim_sec
    return int(new_duration)

df["duration"] = df.apply(get_trimmed_duration, axis=1)
df = df.dropna()

df["videoid"] = df["videoid"].str.split("/").str[1]

df.to_csv("missing_durations.csv", index=False)
print("Done! 写入 missing_durations.csv")
