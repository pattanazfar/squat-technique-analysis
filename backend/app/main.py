import os
import re
import shutil
import uuid
from copy import deepcopy
from pathlib import Path
import cv2
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import text
from sqlalchemy.orm import Session
from .database import Base, engine, get_db
from .models import User, Video
from .analyzer import _criteria_summary
from .schemas import ChatRequest, ChatResponse, Credentials, DepthReview, UserOut, VideoOut
from .security import create_token, current_user, hash_password, verify_password
from .tasks import process_video

Base.metadata.create_all(bind=engine)
app = FastAPI(title="Squat Evidence API")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
PROJECT_ROOT = Path(__file__).resolve().parents[2]
configured_media_root = os.getenv("MEDIA_ROOT")
# Resolve relative paths against the project, not Uvicorn's current directory.
# The old Docker value intentionally continues to map to local project media.
if configured_media_root in {None, "", "/app/media"}:
    MEDIA_ROOT = PROJECT_ROOT / "media"
else:
    configured_media_path = Path(configured_media_root)
    MEDIA_ROOT = configured_media_path if configured_media_path.is_absolute() else (PROJECT_ROOT / configured_media_path).resolve()
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "250")) * 1024 * 1024
ALLOWED = {".mp4", ".mov"}

def user_dep(request: Request, db: Session = Depends(get_db)):
    return current_user(request, db)

def output(video: Video) -> dict:
    return {"id": video.id, "original_name": video.original_name, "status": video.status,
            "progress": video.progress, "error": video.error, "report": video.report}


def _chat_status(status: str) -> str:
    return {
        "meets_standard": "meets the standard",
        "does_not_meet_standard": "does not meet the standard",
        "cannot_assess": "could not be assessed from this video",
        "insufficient_evidence": "has insufficient video evidence",
        "observed": "was observed",
    }.get(status, status.replace("_", " "))


def _chat_repetition(message: str) -> int | None:
    match = re.search(r"\b(?:rep|repetition)\s*(\d+)\b", message.lower())
    return int(match.group(1)) if match else None


def _chat_criteria(message: str) -> set[str]:
    question = message.lower()
    criteria = set()
    keyword_groups = {
        "depth": ("depth", "parallel", "deep"),
        "hip_drive": ("hip drive", "drive out", "chest first"),
        "bar_path": ("bar path", "mid-foot", "midfoot", "bar over"),
        "back_angle": ("back angle", "torso", "back position"),
        "knees_out": ("knees", "knee tracking"),
        "gaze": ("gaze", "eyes", "look down"),
        "bar_placement": ("bar placement", "low bar", "bar position"),
        "stance": ("stance", "toe angle", "toes"),
    }
    for criterion, keywords in keyword_groups.items():
        if any(keyword in question for keyword in keywords):
            criteria.add(criterion)
    return criteria


def _chat_citation(finding: dict) -> dict:
    return {
        "repetition": finding.get("repetition"),
        "timestamp_seconds": finding.get("timestamp_seconds"),
        "source_pages": finding.get("source_pages", []),
    }


def _report_chat_answer(report: dict, message: str) -> dict:
    """Explain the saved report without generating new technique verdicts."""
    findings = report.get("findings", [])
    requested_repetition = _chat_repetition(message)
    requested_criteria = _chat_criteria(message)
    selected = [
        finding for finding in findings
        if (requested_repetition is None or finding.get("repetition") == requested_repetition)
        and (not requested_criteria or finding.get("criterion") in requested_criteria)
    ]

    if requested_repetition is not None and not any(
        finding.get("repetition") == requested_repetition for finding in findings
    ):
        return {
            "answer": f"Rep {requested_repetition} was not detected in this video. Choose one of the repetitions shown in the report, or ask about the overall result.",
            "citations": [],
        }

    if selected:
        question = message.lower()
        wants_improvement = any(word in question for word in ("improve", "fix", "work on", "cue", "advice", "how can"))
        sentences = []
        citations = []
        seen_citations = set()
        for finding in selected[:4]:
            rep = finding.get("repetition")
            timestamp = finding.get("timestamp_seconds")
            title = finding.get("title", "This check")
            explanation = finding.get("explanation", "No explanation was recorded.")
            sentences.append(f"Rep {rep} at {timestamp}s: {title} {_chat_status(finding.get('status', 'observed'))}. {explanation}")
            if wants_improvement and finding.get("feedback"):
                sentences.append(f"Coaching cue: {finding['feedback']}")
            citation = _chat_citation(finding)
            key = (citation["repetition"], citation["timestamp_seconds"], tuple(citation["source_pages"]))
            if key not in seen_citations:
                citations.append(citation)
                seen_citations.add(key)
        return {
            "answer": "\n\n".join(sentences),
            "citations": citations,
        }

    if not findings:
        return {
            "answer": "This completed analysis has no technique findings to explain. Re-analyze the video, then try again.",
            "citations": [],
        }

    repetitions = report.get("summary", {}).get("repetitions_detected", 0)
    concerns = [finding for finding in findings if finding.get("status") == "does_not_meet_standard"]
    if concerns:
        titles = ", ".join(dict.fromkeys(finding.get("title", "a check") for finding in concerns[:3]))
        answer = f"This video has {repetitions} detected repetitions. The report flagged {titles}. Ask about a specific rep, depth, hip drive, or bar position for the recorded evidence."
    else:
        answer = f"This video has {repetitions} detected repetitions. Ask about a specific rep, depth, hip drive, or bar position and I will explain the recorded result."
    return {"answer": answer, "citations": []}

@app.get("/health")
def health(): return {"ok": True}

@app.get("/health/database")
def database_health(db: Session = Depends(get_db)):
    """Return a non-sensitive confirmation of the active database and tables."""
    tables = [row[0] for row in db.execute(text("select table_name from information_schema.tables where table_schema = current_schema() order by table_name"))]
    return {"ok": {"users", "videos"}.issubset(tables), "tables": tables}

@app.post("/auth/register", response_model=UserOut)
def register(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    email = credentials.email.lower()
    if db.query(User).filter_by(email=email).first(): raise HTTPException(409, "Email is already registered")
    user = User(email=email, password_hash=hash_password(credentials.password)); db.add(user); db.commit(); db.refresh(user)
    response.set_cookie("session", create_token(user), httponly=True, samesite="lax", secure=False, max_age=604800)
    return user

@app.post("/auth/login", response_model=UserOut)
def login(credentials: Credentials, response: Response, db: Session = Depends(get_db)):
    user = db.query(User).filter_by(email=credentials.email.lower()).first()
    if not user or not verify_password(credentials.password, user.password_hash): raise HTTPException(401, "Invalid email or password")
    response.set_cookie("session", create_token(user), httponly=True, samesite="lax", secure=False, max_age=604800)
    return user

@app.post("/auth/logout")
def logout(response: Response):
    response.delete_cookie("session"); return {"ok": True}

@app.get("/auth/me", response_model=UserOut)
def me(user: User = Depends(user_dep)): return user

@app.post("/videos", response_model=VideoOut)
def upload(file: UploadFile = File(...), user: User = Depends(user_dep), db: Session = Depends(get_db)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED: raise HTTPException(415, "Only MP4 and MOV are supported")
    video_id = str(uuid.uuid4()); directory = MEDIA_ROOT / str(user.id) / video_id; directory.mkdir(parents=True)
    destination = directory / f"original{suffix}"; total = 0
    with destination.open("wb") as stream:
        while chunk := file.file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_BYTES:
                stream.close(); destination.unlink(missing_ok=True); shutil.rmtree(directory, ignore_errors=True)
                raise HTTPException(413, "Upload exceeds configured size limit")
            stream.write(chunk)
    capture = cv2.VideoCapture(str(destination))
    fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(cv2.CAP_PROP_FRAME_COUNT)
    width, height = capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    capture.release()
    duration = frames / fps if fps else 0
    if not fps or duration <= 0 or duration > 60 or width > 1920 or height > 1080:
        shutil.rmtree(directory, ignore_errors=True)
        raise HTTPException(422, "Use a decodable MP4/MOV no longer than 60 seconds and no larger than 1080p")
    video = Video(id=video_id, user_id=user.id, original_name=Path(file.filename).name, source_path=str(destination))
    db.add(video); db.commit(); return output(video)

@app.get("/videos", response_model=list[VideoOut])
def list_videos(user: User = Depends(user_dep), db: Session = Depends(get_db)):
    return [output(v) for v in db.query(Video).filter_by(user_id=user.id).order_by(Video.created_at.desc()).all()]

@app.get("/videos/{video_id}", response_model=VideoOut)
def get_video(video_id: str, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id: raise HTTPException(404, "Video not found")
    return output(video)

@app.post("/videos/{video_id}/analysis", response_model=VideoOut)
def start_analysis(video_id: str, background_tasks: BackgroundTasks, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id: raise HTTPException(404, "Video not found")
    if video.status in {"queued", "processing"}: return output(video)
    video.status, video.progress, video.error, video.report = "queued", 0, None, None; db.commit()
    background_tasks.add_task(process_video, video_id)
    return output(video)


@app.post("/videos/{video_id}/depth-review", response_model=VideoOut)
def review_depth(video_id: str, review: DepthReview, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    """Persist a user-confirmed hip-crease/patella depth assessment.

    This is deliberately a review fallback for a visibly incorrect pose point,
    not an automated model score. Coordinates are normalised to the displayed
    detected-bottom frame and stay in the evidence report.
    """
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id:
        raise HTTPException(404, "Video not found")
    if video.status != "complete" or not video.report:
        raise HTTPException(409, "Complete analysis is required before reviewing depth")

    # JSON columns do not track in-place nested mutations. Work on an isolated
    # copy so SQLAlchemy reliably persists the reviewed finding.
    report = deepcopy(video.report)
    repetitions = {item.get("number") for item in report.get("repetitions", [])}
    if review.repetition not in repetitions:
        raise HTTPException(404, "Repetition not found")
    finding = next((item for item in report.get("findings", []) if item.get("repetition") == review.repetition and item.get("criterion") == "depth"), None)
    if not finding:
        raise HTTPException(404, "Depth finding not found")

    delta = review.hip_crease_y - review.patella_top_y
    depth_status = "meets_standard" if delta > 0 else "does_not_meet_standard"
    position = "below" if delta > 0 else "above" if delta < 0 else "level with"
    finding.update({
        "status": depth_status,
        "measurement": {
            "hip_crease_y_normalized": review.hip_crease_y,
            "patella_top_y_normalized": review.patella_top_y,
            "hip_crease_minus_patella_normalized": delta,
            "assessment_method": "user_confirmed_reference_landmarks",
        },
        "confidence": 1.0,
        "explanation": f"On the bottom frame, the selected hip crease is {position} the top of the patella.",
        "feedback": "Keep using the source landmarks - hip crease and top of patella - when reviewing depth.",
    })
    report["summary"] = {**report.get("summary", {}), "criteria_summary": _criteria_summary(report.get("findings", []))}
    video.report = report
    db.commit()
    db.refresh(video)
    return output(video)


@app.post("/videos/{video_id}/chat", response_model=ChatResponse)
def chat_about_video(video_id: str, chat: ChatRequest, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id:
        raise HTTPException(404, "Video not found")
    if video.status != "complete" or not video.report:
        raise HTTPException(409, "Complete analysis is required before asking the coach")
    return _report_chat_answer(video.report, chat.message)


@app.get("/videos/{video_id}/media/{kind}")
def media(video_id: str, kind: str, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id: raise HTTPException(404, "Video not found")
    path = video.source_path if kind == "original" else video.annotated_path if kind == "annotated" else None
    if not path or not Path(path).is_file(): raise HTTPException(404, "Media not available")
    return FileResponse(path, media_type="video/mp4")

@app.delete("/videos/{video_id}")
def delete_video(video_id: str, user: User = Depends(user_dep), db: Session = Depends(get_db)):
    video = db.get(Video, video_id)
    if not video or video.user_id != user.id: raise HTTPException(404, "Video not found")
    source_directory = Path(video.source_path).parent
    annotated_directory = Path(video.annotated_path).parent if video.annotated_path else None
    db.delete(video); db.commit()
    shutil.rmtree(source_directory, ignore_errors=True)
    if annotated_directory and annotated_directory != source_directory:
        shutil.rmtree(annotated_directory, ignore_errors=True)
    return {"ok": True}
