# Streamer Content Analysis Tool

Streamer Content Analysis Tool helps creators find moments in a recorded YouTube stream that drew a strong audience response. It lines up chat activity, donations, and replay data with what was happening on screen. Creators can then jump straight to a peak and watch the surrounding footage.

We built the prototype during a hackathon and tried it on Linus Tech Tips PC builds. We tailored the visual analysis to the channel by asking which components were on the workbench, how many boxes were in view, and how much RGB lighting was visible. That let us explore questions such as whether chat picked up when the hosts unboxed a new component.

## Results

The dashboard flagged **six moments in a stream lasting about 2 hours and 20 minutes**. The first appeared at **32:20**, and the largest marked peak came just after **56 minutes**. Each marked moment has a link back to that point in the recording.

![Dashboard showing six engagement peaks over a PC build stream, with the number of people smiling overlaid in red](assets/dashboard.jpg)

The blue line shows audience engagement averaged over the previous 100 seconds. Red stars mark unusually high local peaks. The thin red line uses the right axis and shows how many people the model detected smiling in each sampled frame.

Near the 56-minute mark, a smile appeared close to the largest marked peak. Between 1:19 and 1:30, the model detected several more smiles while engagement stayed relatively low. A creator reviewing the recording could compare those segments to see what else was happening when the audience responded.

The decision tree relied most on the number of people smiling (50.76% of its feature importance), followed by visible brand logos (38.77%) and people reacting emotionally (10.47%). These weights describe how the tree separated high and low engagement. They cannot establish what caused viewers to respond.

Processing a two-hour video took about **30 minutes** on the hackathon setup. Once processing finished, we could adjust the smoothing window and switch between visual features without running the models again.

## How it works

- **Audience activity.** The tool counts messages and donations in 20-second windows and scales each rate relative to the stream. Messages contribute 80% of the activity score and donations contribute 20%. When YouTube replay data is available, the final score gives equal weight to audience activity and replay intensity.
- **Video.** FFmpeg samples roughly one frame per minute. LLaVA answers a set of questions about the people, objects, and actions in each frame. Changing the questions adapts the analysis to a different kind of stream.
- **Audio.** Whisper transcribes speech with timestamps. A sentiment classifier and Mistral extract cues such as humor, sponsor mentions, and questions directed at viewers. The prototype processes audio separately from the visual analysis.
- **Modeling.** Each sampled frame gets the engagement score for its 20-second window. Scores above 0.5 count as high engagement. A shallow decision tree learns to distinguish high and low engagement from visual features and ranks those features by importance.
- **Review.** The dashboard highlights local peaks that reach the 90th percentile of the smoothed engagement scores. Creators can select a feature to overlay, adjust the smoothing window, and follow a timestamp to YouTube.

## Repository layout

| Directory | What you'll find |
| --- | --- |
| `source/data_acquisition/` | The example URL list, YouTube downloader, and FFmpeg preprocessing scripts |
| `source/feature_extraction/image/` | LLaVA prompts and the frame analysis script |
| `source/feature_extraction/audio/` | Speech transcription, sentiment analysis, and transcript prompts |
| `source/label_extraction/` | Chat parsing and engagement scoring |
| `source/training/` | Feature preparation, timestamp matching, and decision tree training |
| `source/frontend/` | The Streamlit dashboard, feature rankings, and example plots |

## Running the prototype

Use **Python 3.12**, **Poetry**, and **FFmpeg**. Start each command block at the repository root. The downloader and the two feature extractors each have their own Poetry environment. Labeling, training, and the dashboard share the environment in `source/`.

The original recordings and training data are not included. The examples use `/mnt-persist/data` as a writable data directory. If you choose another location, replace that path in the commands, the three training scripts, and `source/frontend/frontend.py`.

### 1. Prepare the recordings

If you already have recordings and YouTube live chat replays, arrange them in numbered folders like this and skip the download step.

```text
/mnt-persist/data/
└── 1/
    └── raw/
        ├── stream.mp4
        ├── stream.live_chat.json
        └── stream.info.json
```

The chat replay should contain one JSON object per line. Include the optional `.info.json` only if it contains a usable replay heatmap.

For fresh downloads, put one YouTube URL per line in `source/data_acquisition/videos.txt`. Line numbers determine the folder numbers. In `download-data.py`, uncomment the call to `download_video_and_chat(...)` immediately before `download_video_info(...)` in `main()`. By default, only the metadata step runs, and it skips folders without `raw/done.txt`.

Use a fresh output directory for downloads. The downloader clears incomplete `raw/` folders before retrying. Replace the cookie path below with your own local cookie file.

```bash
cd source/data_acquisition
poetry install --no-root
poetry run python download-data.py videos.txt --output_path /mnt-persist/data --cookies_file /absolute/path/to/cookies.txt
```

### 2. Extract frames and audio

Run preprocessing once across all numbered folders. FFmpeg writes timestamped JPEGs to each video's `images/` directory and an MP3 beside that directory.

```bash
cd source/data_acquisition
poetry install --no-root
poetry run python preprocess-videos.py /mnt-persist/data
```

### 3. Analyze each recording

The first run downloads model weights. Allow enough disk space and memory for the models. Run the image extractor once per video, passing the numbered folder that contains `images/`. It writes one set of features per frame to `feature_video/`.

```bash
cd source/feature_extraction/image
poetry install --no-root
poetry run python extract.py /mnt-persist/data/1
```

**Audio analysis is optional** for the dashboard. It requires a CUDA GPU and an additional `librosa` installation. Substitute the actual MP3 name below. The extractor processes complete ten-minute chunks and writes the timestamped transcript and sentiment labels to `*_audio_raw.npy` and the speech features to `feature_audio/`. Both extractors accept `--debug` for human-readable output.

```bash
cd source/feature_extraction/audio
poetry install --no-root
poetry run python -m pip install librosa
poetry run python extract.py /mnt-persist/data/1/stream.mp3
```

### 4. Label engagement and train the tree

Set `finished_videos` in `source/training/preprocess.py` to the folder numbers you processed, for example `[1, 2, 3]`. The original selection covers folders 1–24 except 14, 15, and 17. Keep the 20-second label window because the merge script and dashboard assume that interval.

```bash
cd source
poetry install --no-root
poetry run python label_extraction/extract_chat_metadata.py /mnt-persist/data -wl 20
poetry run python training/preprocess.py
poetry run python training/merge_video_and_labels.py
poetry run python training/train_rules.py
```

Each `raw/` folder receives a cleaned chat log and a `*_labels.csv` table. The training scripts write `video_features_one_hot.csv` and `merged_video_labels.csv` to the data directory. Training prints the tree rules and updates `source/frontend/top_features.csv`.

If training finds no usable examples, check the merged `score` column. The tree needs complete rows on both sides of 0.5. A constant message or donation rate, including a stream with no donations, can leave scores blank during normalization.

### 5. Open the dashboard

In `source/frontend/frontend.py`, point `chat_data` to the chosen recording's `*_labels.csv`. Set the `video_number` filter and `YOUTUBE_VIDEO_URL` to the same recording. Change the absolute path used by `feature_importances` to `frontend/top_features.csv` so it resolves from `source/`.

```bash
cd source
poetry run streamlit run frontend/frontend.py
```

Open the local URL printed by Streamlit. Select a feature in the sidebar, adjust the rolling mean window, and use the timestamps below the chart to revisit the highlighted moments.
