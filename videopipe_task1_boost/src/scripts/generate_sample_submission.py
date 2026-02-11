import argparse
import json
import csv
import glob
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="Generate sample_submission.csv by finding videos not in train set.")
    parser.add_argument("--video_dir", required=True, help="Directory containing all mp4 files")
    parser.add_argument("--train_json", required=True, help="Path to qvpipe_train.json")
    parser.add_argument("--output_csv", required=True, help="Path to output sample_submission.csv")
    
    args = parser.parse_args()
    
    # 1. Load train/val keys
    if not os.path.exists(args.train_json):
        print(f"Error: Train JSON not found at {args.train_json}")
        sys.exit(1)
        
    with open(args.train_json, 'r', encoding='utf-8') as f:
        data = json.load(f)
        # qv_pipe_train.json structure: "database": { "video_id": ... } or direct dict { "video_id": ... }
        if "database" in data:
            train_ids = set(data["database"].keys())
        else:
            train_ids = set(data.keys())
            
    print(f"Loaded {len(train_ids)} training/validation IDs.")
    
    # 2. Scan for all videos
    if not os.path.exists(args.video_dir):
        print(f"Error: Video dir not found at {args.video_dir}")
        sys.exit(1)
        
    video_files = glob.glob(os.path.join(args.video_dir, "*.mp4"))
    all_video_ids = set()
    for v in video_files:
        # Filename without extension is the ID
        vid_id = os.path.splitext(os.path.basename(v))[0]
        all_video_ids.add(vid_id)
        
    print(f"Found {len(all_video_ids)} total video files.")
    
    # 3. Identify test IDs
    test_ids = list(all_video_ids - train_ids)
    test_ids.sort()
    
    print(f"Identified {len(test_ids)} test set videos (not in train json).")
    
    if len(test_ids) == 0:
        print("Warning: No test videos found! Check if paths are correct.")
    
    # 4. Write CSV
    # Columns: video_id, 0, 1, ... 16
    # Classes are 0-16 based on qvpipe_dataset.py analysis
    header = ["video_id"] + [str(i) for i in range(17)]
    
    with open(args.output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        for vid in test_ids:
            # Fill with 0.0 or any placeholder, valid float required
            row = [vid] + [0.0] * 17
            writer.writerow(row)
            
    print(f"Successfully wrote {args.output_csv}")

if __name__ == "__main__":
    main()
