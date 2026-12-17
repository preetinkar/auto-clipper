# Pipeline rewrite

## Install and check (Windows PowerShell, inside the repo)
    pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python
    pip install -r requirements.txt
    python -m unittest discover tests
    python main.py --resume <campaign_id> --dry-run    # renders, QAs, writes copy; posts nothing

## Behaviour that changed
- State lives in output/<id>/manifest.json. Don't delete it: it prevents duplicate uploads.
- Publish status `unknown` = the click happened but no confirmation. Check the channel by hand. If it is
  not there, delete that platform entry from the manifest to retry.
- Vision AI down -> clip is `qa_deferred`, never posted, re-checked next run.
  QA_ALLOW_LOCAL_ONLY=1 overrides (not recommended).
- Campaigns with uploads from the old code are not posted to again without --allow-legacy-republish.
- YouTube uploads tick "paid promotion". If the box can't be found, the upload continues with #ad
  in the description. YT_PAID_PROMOTION=off disables both.
- A campaign whose join cannot be confirmed is skipped.
- Stitched clips use hard cuts with 30 ms audio fades, not crossfades.
- Silent videos are planned from keyframes only (no proxy video upload).
- Creator handle web search removed.
- Source files are kept unless you pass --cleanup.

## Running unattended
    python main.py --auto-all --loop --cleanup
Without --loop it does one round of --limit campaigns (default 4). Footage found by YouTube search is
refused unless ALLOW_SEARCH_FOOTAGE=1.

## Settings (.env)
    GEMINI_MODEL_CHAIN=gemini-3.5-flash,gemini-3.5-flash-lite
    VISUAL_DIRECTOR_MODELS=gemini-3.5-flash,gemini-3.5-flash-lite
    MAX_YOUTUBE_PER_24H=6
    MAX_INSTAGRAM_PER_24H=6
    RENDER_WORKERS=2
    VIDEO_ENCODER=            (blank = auto; or libx264, h264_qsv, h264_nvenc, h264_amf)

Each campaign's extracted rules are in work/<id>/compliance.json. Read it on the first run of a campaign.
