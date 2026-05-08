import os
import subprocess
import re
import multiprocessing
from pathlib import Path
from multiprocessing import Manager

def process_single_video(args):
    """
    Process a single video file.
    args = (video_path, output_root_dir, error_queue)
    Errors (not found, probe/crop failures) will be recorded to error_queue.
    """
    video_path, output_root_dir, error_queue = args
    output_root = Path(output_root_dir)
    
    # 1. Basic existence check
    if not os.path.exists(video_path):
        print(f"Skipping: {video_path} does not exist")
        error_queue.put(video_path)  # Record as error
        return

    # 2. Get crop ratio according to year in the path
    year_match = re.search(r'/(\d{4})/', video_path)
    year_ratios = {
        '2011': 1/14, '2012': 1/14, '2013': 1/12, '2014': 1.1/9,
        '2015': 1.1/9, '2016': 1.2/10, '2017': 1.2/10, '2018': 1.2/10,
        '2019': 1.2/10, '2020': 1.2/10
    }
    remove_ratio = year_ratios.get(year_match.group(1), 1/10) if year_match else 1/10

    # 3. Construct output path, keeping relative structure
    vp = Path(video_path)
    try:
        # Extract path after "video_test" to preserve subdirectory structure
        rel_path = Path(*vp.parts[vp.parts.index("video_test")+1:])
    except ValueError:
        rel_path = Path(*vp.parts[-2:])
    output_file = output_root / rel_path.parent / f"{vp.stem}{vp.suffix}"

    # 4. Skip if already processed
    # if output_file.exists():
    #     print(f"Skipping: {output_file.name} already exists")
    #     return
    output_file.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists

    # 5. Get video width/height using ffprobe
    try:
        probe = subprocess.run(
            ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
             '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', video_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30
        )
        width_height = probe.stdout.strip()
        if not width_height or 'x' not in width_height:
            raise ValueError("No width/height found")
        width, height = map(int, width_height.split('x'))
    except Exception as e:
        print(f"Failed ({vp.name}): cannot get video resolution - {str(e)[:50]}")
        error_queue.put(video_path)
        return

    # 6. Crop video using ffmpeg (ultrafast settings)
    # Calculate crop height
    raw_crop_height = int(height * (1 - remove_ratio))
    # IMPORTANT: Ensure crop dimensions are divisible by 2 (required for yuv420p)
    crop_height = raw_crop_height - (raw_crop_height % 2)

    crop_cmd = [
        'ffmpeg', '-i', video_path,
        '-filter:v', f'crop={width}:{crop_height}:0:0',
        '-c:v', 'libx264',
        '-preset', 'Medium',
        '-crf', '18',
        '-g', '30',
        '-pix_fmt', 'yuv420p',
        '-c:a', 'copy',
        '-y', '-loglevel', 'error',
        str(output_file)
    ]
    try:
        subprocess.run(crop_cmd, timeout=300, check=True)
        print(f"Done: {vp.name} → {output_file.name}")
    except Exception as e:
        print(f"Failed ({vp.name}): crop error - {str(e)[:50]}")
        error_queue.put(video_path)
        return


def crop_videos(file_list, output_root, error_file="errors.txt"):
    """
    Main function: load video list and process with multiprocessing.
    Error paths will be saved to error_file at the end.
    """
    if not os.path.exists(file_list):
        print(f"Error: list file {file_list} does not exist")
        return
    with open(file_list, 'r', encoding='utf-8') as f:
        video_paths = [line.strip() for line in f if line.strip()]
    if not video_paths:
        print("Error: video list is empty")
        return

    process_num = min(multiprocessing.cpu_count(), 64)
    print(f"Launching {process_num} processes for {len(video_paths)} videos")

    with Manager() as manager:
        error_queue = manager.Queue()
        with multiprocessing.Pool(process_num) as pool:
            task_args = [(path, output_root, error_queue) for path in video_paths]
            pool.map(process_single_video, task_args)
        # Collect errors at end
        errors = []
        while not error_queue.empty():
            errors.append(error_queue.get())
        if errors:
            with open(error_file, 'w', encoding='utf-8') as ef:
                ef.write('\n'.join(errors))
            print(f"Error paths saved to {error_file}")

    print("All tasks finished.")

if __name__ == "__main__":
    VIDEO_LIST = "/path/to/muss/Videos/videos/filelist.txt"
    OUTPUT_DIR = "/path/to/muss/Videos/videos_crop_watermark"
    ERROR_FILE = "./watermark_errors.txt"

    multiprocessing.set_start_method('fork', force=True)
    crop_videos(VIDEO_LIST, OUTPUT_DIR, error_file=ERROR_FILE)
