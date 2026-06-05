import json
import os
import shutil

from fastapi import FastAPI, Query, UploadFile, File, HTTPException, Depends, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.orm import Session

from database import get_db, SessionLocal, User, Message, PDFDoc
from auth import hash_password, verify_password, create_token, decode_token
from rag import (
    stream_answer,
    add_file_to_index,
    delete_file_from_index,
    STORAGE_ROOT,
    SUPPORTED_EXTENSIONS,
)

app = FastAPI(title="Zanbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security   = HTTPBearer()
UPLOAD_DIR = os.path.join(STORAGE_ROOT, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Auth helper ───────────────────────────────────────────────
def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
):
    payload = decode_token(credentials.credentials)
    if not payload:
        raise HTTPException(status_code=401, detail="Invalid or expired token.")

    user = db.query(User).filter(User.id == int(payload["sub"])).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found.")
    return user


# ── Frontend ──────────────────────────────────────────────────
@app.get("/")
def serve_home():
    return FileResponse("index.html")

@app.get("/login-page")
def serve_login():
    return FileResponse("login.html")


# ── Register ──────────────────────────────────────────────────
@app.post("/register")
def register(
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    if len(username) < 3:
        raise HTTPException(status_code=400, detail="Username must be at least 3 characters.")
    if len(password) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if db.query(User).filter(User.username == username).first():
        raise HTTPException(status_code=400, detail="Username already taken.")

    user = User(username=username, password=hash_password(password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"token": create_token(user.id, user.username), "username": user.username}


# ── Login ─────────────────────────────────────────────────────
@app.post("/login")
def login(
    username: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(password, user.password):
        raise HTTPException(status_code=401, detail="Incorrect username or password.")
    return {"token": create_token(user.id, user.username), "username": user.username}


# ── Ask — streaming SSE ───────────────────────────────────────
@app.get("/ask")
async def ask(
    question: str = Query(..., min_length=1),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    history = (
        db.query(Message)
        .filter(Message.user_id == current_user.id)
        .order_by(Message.timestamp.desc())
        .limit(10)
        .all()
    )
    history.reverse()

    user_id   = current_user.id
    full_ans  = []

    def generate():
        try:
            for payload_json in stream_answer(question, history, user_id):
                payload = json.loads(payload_json)

                if payload["type"] == "token":
                    full_ans.append(payload["value"])
                    # Send token to frontend
                    yield f"data: {json.dumps({'type': 'token', 'value': payload['value']})}\n\n"

                elif payload["type"] == "sources":
                    # Send source list to frontend
                    yield f"data: {json.dumps({'type': 'sources', 'value': payload['value']})}\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'value': str(e)})}\n\n"

        finally:
            # Save complete answer to DB
            complete_text = "".join(full_ans)
            db2 = SessionLocal()
            try:
                db2.add(Message(user_id=user_id, role="user", content=question))
                db2.add(Message(user_id=user_id, role="bot",  content=complete_text))
                db2.commit()
            finally:
                db2.close()
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control":               "no-cache",
            "X-Accel-Buffering":           "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


# ── Chat history ──────────────────────────────────────────────
@app.get("/history")
def get_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    messages = (
        db.query(Message)
        .filter(Message.user_id == current_user.id)
        .order_by(Message.timestamp.asc())
        .all()
    )
    return [{"role": m.role, "content": m.content} for m in messages]


@app.delete("/history")
def clear_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    db.query(Message).filter(Message.user_id == current_user.id).delete()
    db.commit()
    return {"message": "Chat history cleared."}


# ── Upload file — Feature 3: all supported types ──────────────
@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # Validate extension
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    user_folder = os.path.join(UPLOAD_DIR, f"user_{current_user.id}")
    os.makedirs(user_folder, exist_ok=True)
    file_path = os.path.join(user_folder, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Save DB record
        doc_record = PDFDoc(
            user_id   = current_user.id,
            filename  = file.filename,
            file_path = file_path,
        )
        db.add(doc_record)
        db.commit()
        db.refresh(doc_record)

        chunk_count = add_file_to_index(file_path, current_user.id, doc_record.id)
        doc_record.chunk_count = chunk_count
        db.commit()

        return JSONResponse({
            "message":     f"{file.filename} uploaded and indexed.",
            "pdf_id":      doc_record.id,
            "filename":    file.filename,
            "chunk_count": chunk_count,
        })

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── List documents ────────────────────────────────────────────
@app.get("/pdfs")
def list_pdfs(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    docs = (
        db.query(PDFDoc)
        .filter(PDFDoc.user_id == current_user.id)
        .order_by(PDFDoc.uploaded_at.asc())
        .all()
    )
    return [
        {
            "id":          d.id,
            "filename":    d.filename,
            "chunk_count": d.chunk_count,
            "uploaded_at": d.uploaded_at.isoformat(),
        }
        for d in docs
    ]


# ── Delete document ───────────────────────────────────────────
@app.delete("/pdfs/{doc_id}")
def delete_pdf(
    doc_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    doc = db.query(PDFDoc).filter(
        PDFDoc.id      == doc_id,
        PDFDoc.user_id == current_user.id,
    ).first()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        delete_file_from_index(current_user.id, doc_id)
        if os.path.exists(doc.file_path):
            os.remove(doc.file_path)
        db.delete(doc)
        db.commit()
        return {"message": f"{doc.filename} deleted successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))