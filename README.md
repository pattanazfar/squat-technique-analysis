# Squat Evidence

Consumer-facing, source-grounded barbell squat analysis. The system uses local pose estimation and conservative computer vision; it reports insufficient video evidence whenever a measurement is unreliable.

## Run locally - no Docker

Prerequisites: Python 3.12, Node.js 20+, and PostgreSQL 16+. The Python dependencies provide the video encoder and MediaPipe Pose Full model; no system-wide FFmpeg installation is needed.

1. Create a PostgreSQL database and user:
   ```sql
   CREATE USER squat WITH PASSWORD 'choose-a-password';
   CREATE DATABASE squat OWNER squat;
   ```
2. Copy `.env.example` to `.env`. Set `DATABASE_URL` to that local database, use the matching password, and set a unique `JWT_SECRET`.
3. Create and activate the backend virtual environment, then install its packages:
   ```powershell
   cd backend
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
4. With the virtual environment still active, start the API from `backend`:
   ```powershell
   uvicorn app.main:app --reload --port 8000
   ```
5. In a separate terminal, start the React app:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```
6. Open http://localhost:5173, create an account, upload an MP4/MOV side-view video, and start analysis.

The first analysis may take a moment while MediaPipe Pose Full initializes. Uploads are retained in `./media` until deleted through the app. The intended recording is a stable side view with the whole body, feet, and bar in frame.

## Architecture and limits

React provides the user journey. FastAPI exposes authenticated APIs and runs local background analysis using MediaPipe Pose Full (33 landmarks, model complexity 1) and OpenCV. PostgreSQL stores reports and media lives in the project's local `media/` directory. The editable reference skill is at `reference/squat_reference_skill.json` and determines which checks can be made from side-view video.

This is a technique-observation tool, not medical or safety advice. MediaPipe landmarks cannot independently establish camera orientation or substitute a pose hip/knee joint for the source's hip crease/patella landmarks. Bar detection and landmark inference can fail with occlusion, poor light, or a cropped frame; the report makes those limits explicit rather than inventing precision.

## Verify the build

```powershell
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check

cd ..\frontend
npm run build
```

The API exposes `GET /health` and `GET /health/database` for local checks. The browser UI shows byte-level upload progress, server-side processing progress, a browser-playable annotated video, and per-repetition timestamps. If a pose proxy cannot establish depth, the reviewer can open the detected bottom frame, select the hip crease and top of patella, and save an auditable user-confirmed depth result.

## Evidence runs

Use the assignment common sample link: https://youtube.com/shorts/TRvg083BrXY?si=qXAnreEaVGVgQ_LQ. Obtain any external video only where you have permission and upload it normally. A cropped or occluded side-view clip should report insufficient evidence rather than an invented score.

For a reviewer-ready walkthrough, requirement coverage, local cost model, and the submission evidence checklist, see [SUBMISSION.md](SUBMISSION.md).
