"""
SpeakBuddy Speech Service - FastAPI Application
"""

import asyncio
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor

from fastapi import FastAPI, HTTPException, UploadFile, File, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import config
from . import tts
from . import stt


# Thread pool
executor = ThreadPoolExecutor(max_workers=config.THREAD_POOL_WORKERS)


# ============== Lifespan ==============
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("=" * 50)
    print("Starting SpeakBuddy Speech Service...")
    print("=" * 50)
    
    loop = asyncio.get_event_loop()
    
    # Load models
    try:
        await asyncio.gather(
            loop.run_in_executor(executor, tts.load_model),
            loop.run_in_executor(executor, stt.load_model)
        )
    except Exception as e:
        print(f"Model loading error: {e}")
    
    print("=" * 50)
    print("Service Ready!")
    print("=" * 50)
    
    yield
    
    executor.shutdown(wait=False)


# ============== App ==============
app = FastAPI(
    title="SpeakBuddy Speech Service",
    description="TTS (Kokoro) + STT (Whisper) API",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== Models ==============
class TTSRequest(BaseModel):
    text: str
    voice: str = "af_heart"
    speed: float = 0.95


class STTResponse(BaseModel):
    success: bool
    text: str
    language: str
    confidence: float
    processing_time: float


class HealthResponse(BaseModel):
    status: str
    tts_ready: bool
    stt_ready: bool


# ============== Routes ==============
@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check"""
    tts_ok = stt_ok = False
    
    try:
        tts.load_model()
        tts_ok = True
    except: pass
    
    try:
        stt.load_model()
        stt_ok = True
    except: pass
    
    return HealthResponse(
        status="healthy" if (tts_ok and stt_ok) else "degraded",
        tts_ready=tts_ok,
        stt_ready=stt_ok
    )


@app.post("/tts")
async def tts_post(request: TTSRequest):
    """Text-to-Speech (POST)"""
    try:
        loop = asyncio.get_event_loop()
        buffer, proc_time, duration = await loop.run_in_executor(
            executor,
            lambda: tts.synthesize(request.text, request.voice, request.speed)
        )
        
        return StreamingResponse(
            buffer,
            media_type="audio/wav",
            headers={
                "X-Processing-Time": f"{proc_time:.3f}",
                "X-Audio-Duration": f"{duration:.3f}"
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tts")
async def tts_get(
    text: str = Query(..., max_length=1000),
    voice: str = Query("af_heart"),
    speed: float = Query(0.95)
):
    """Text-to-Speech (GET) - for audio elements"""
    return await tts_post(TTSRequest(text=text, voice=voice, speed=speed))


@app.post("/stt", response_model=STTResponse)
async def stt_post(
    file: UploadFile = File(...),
    language: str = Query(None)
):
    """Speech-to-Text"""
    audio_data = await file.read()
    
    if not audio_data:
        raise HTTPException(status_code=400, detail="Empty file")
    
    try:
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            executor,
            lambda: stt.transcribe(audio_data, language)
        )
        
        return STTResponse(
            success=True,
            text=result.text,
            language=result.language,
            confidence=result.confidence,
            processing_time=result.processing_time
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/voices")
async def voices():
    """List available voices"""
    return {"voices": tts.get_voices()}


# ============== Main ==============
if __name__ == "__main__":
    import uvicorn
    import os
    
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)
