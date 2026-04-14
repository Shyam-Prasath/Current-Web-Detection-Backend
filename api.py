from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from src.feature_extraction.video_features import run_head_pose_stream

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"message": "Backend running"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):

    await websocket.accept()

    print("🔥 WebSocket connected")

    async for data in run_head_pose_stream():
        await websocket.send_json(data)