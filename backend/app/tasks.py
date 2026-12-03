import os
import uuid
from pathlib import Path
from .database import SessionLocal
from .models import Video
from .analyzer import MEDIA_ROOT, analyze

def process_video(video_id: str):
    db = SessionLocal()
    output = None
    output_directory = None
    try:
        video = db.get(Video, video_id)
        if not video: return
        video.status, video.progress, video.error = "processing", 5, None; db.commit()
        def progress(value):
            video.progress = value; db.commit()
        # Keep generated media in the local project directory. A unique name
        # also avoids a browser file lock during re-analysis.
        output_directory = MEDIA_ROOT / str(video.user_id) / video.id
        output_directory.mkdir(parents=True, exist_ok=True)
        output = str(output_directory / f"annotated-{uuid.uuid4().hex}.mp4")
        video.report = analyze(video.source_path, output, progress)
        video.annotated_path, video.status, video.progress = output, "complete", 100; db.commit()
    except Exception as exc:
        # Generated files are disposable. Do not leave a partial playable video
        # or an OpenCV intermediate behind when encoding/analysis fails.
        if output:
            try:
                Path(output).unlink(missing_ok=True)
            except PermissionError:
                pass
        if output_directory:
            try:
                (output_directory / "annotated-working.mp4").unlink(missing_ok=True)
                (output_directory / "annotated-bottoms-working.mp4").unlink(missing_ok=True)
            except PermissionError:
                pass
        if 'video' in locals() and video:
            video.status, video.error = "failed", str(exc); db.commit()
    finally: db.close()
