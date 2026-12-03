from pydantic import BaseModel, EmailStr, Field

class Credentials(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

class UserOut(BaseModel):
    id: int
    email: EmailStr

class VideoOut(BaseModel):
    id: str
    original_name: str
    status: str
    progress: int
    error: str | None = None
    report: dict | None = None


class DepthReview(BaseModel):
    repetition: int = Field(ge=1)
    hip_crease_y: float = Field(ge=0, le=1)
    patella_top_y: float = Field(ge=0, le=1)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)


class ChatCitation(BaseModel):
    repetition: int | None = None
    timestamp_seconds: float | None = None
    source_pages: list[int] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    citations: list[ChatCitation] = Field(default_factory=list)
