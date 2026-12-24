from dotenv import load_dotenv
import os
import uuid
import logging
import yaml
from livekit import agents
from livekit.agents import AgentSession, Agent, RoomInputOptions
from livekit.agents import BackgroundAudioPlayer, AudioConfig, BuiltinAudioClip
from livekit.agents import JobContext, WorkerOptions, cli, RoomInputOptions
from livekit.plugins import (
    openai,
    cartesia,
    deepgram,
    silero,
    google
)
from livekit.plugins import noise_cancellation
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
from livekit import api

load_dotenv()

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
# Silence all other libraries
for name in logging.root.manager.loggerDict.keys():
    if name != "acmetyres-assistant":
        logging.getLogger(name).setLevel(logging.WARNING)

# Your app logger
logger = logging.getLogger("acmetyres-assistant")
logger.setLevel(logging.INFO)

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# ----------------- Load Prompt from YAML -----------------
def load_prompt_from_yaml(file_path="prompt.yaml"):
    """Load the assistant prompt from a YAML file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            config = yaml.safe_load(file)
            return config.get('prompt', '')
    except FileNotFoundError:
        logger.error(f"Prompt file '{file_path}' not found. Using default prompt.")
        return "You are Acmevoice, an intelligent and helpful AI assistant. You can assist users with a wide variety of tasks including answering questions, having conversations, problem-solving, and providing information on diverse topics. Be conversational, friendly, and helpful."
    except Exception as e:
        logger.error(f"Error loading prompt from YAML: {e}")
        return "You are Acmevoice, an intelligent and helpful AI assistant. You can assist users with a wide variety of tasks including answering questions, having conversations, problem-solving, and providing information on diverse topics. Be conversational, friendly, and helpful."

# Load the prompt
ASSISTANT_PROMPT = load_prompt_from_yaml()
logger.info("Prompt loaded successfully from prompt.yaml")

# ---------------- FastAPI app for token generation ----------------
fastapi_app = FastAPI(title="Acmevoice Assistant API")

# Configure CORS
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@fastapi_app.get('/getToken')
def get_token(
    identity: Optional[str] = Query(default=None),
    name: str = Query(default="User"),
    room: Optional[str] = Query(default=None)
):
    if identity is None:
        identity = f"user-{uuid.uuid4()}"
    
    if room is None:
        room_name = f"room-{uuid.uuid4().hex[:8]}"
    else:
        room_name = room

    token = api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET) \
        .with_identity(identity) \
        .with_name(name) \
        .with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
    jwt = token.to_jwt()

    return JSONResponse({
        "room": room_name,
        "token": jwt
    })

class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=ASSISTANT_PROMPT)


async def entrypoint(ctx: agents.JobContext):
    # An audio player with automated ambient and thinking sounds
    background_audio = BackgroundAudioPlayer(
        ambient_sound=AudioConfig(BuiltinAudioClip.OFFICE_AMBIENCE, volume=1.5),
        thinking_sound=[
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING, volume=0.8),
            AudioConfig(BuiltinAudioClip.KEYBOARD_TYPING2, volume=0.7),
        ],
    )

    session = AgentSession(
        # stt=deepgram.STT(model="nova-3", language="multi"), #no need if using realtime llm
        # llm=openai.LLM(model="gpt-4o-mini"),
        llm=openai.realtime.RealtimeModel(modalities=["text"]),
        # tts=cartesia.TTS(voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
        # tts=cartesia.TTS(model="sonic-2", language="hi", voice="28ca2041-5dda-42df-8123-f58ea9c3da00"),
        tts=google.TTS(
            voice_name="ar-XA-Chirp3-HD-Erinome",
            language="ar-XA",
        ),
        vad=silero.VAD.load(),
        # turn_detection=MultilingualModel(), #cannot be used if using realtime llm, use vad instead.
        preemptive_generation=True, #add: allows the agent to begin generating a response before the user's end of turn is committed
    )

    try:
        await session.start(
            room=ctx.room,
            agent=Assistant(),
            room_input_options=RoomInputOptions(
                # For telephony applications, use `BVCTelephony` instead for best results
                noise_cancellation=noise_cancellation.BVCTelephony(), 
            ),
        )

        await background_audio.start(room=ctx.room, agent_session=session)

        # await session.generate_reply(
        #     instructions="Greet the user and offer your assistance."
        # )

        await session.say(
            "Hello! I'm Acmevoice, your AI assistant. I'm here to help you with any questions or tasks you might have. Would you like to continue in Arabic or English?",
            allow_interruptions=True, #cannot be false if using realtime llm
        )
    except Exception as e:
        # Log unexpected errors but note that DuplexClosed and EOFError are typically non-fatal
        logger.error(f"Error in agent session: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    import threading
    import uvicorn

    def run_fastapi():
        port = int(os.getenv("FASTAPI_PORT", 8034))
        uvicorn.run(fastapi_app, host="0.0.0.0", port=port)

    threading.Thread(target=run_fastapi, daemon=True).start()

    room_name = os.getenv("ROOM_NAME", "acmetyres-room")
    agent_identity = os.getenv("AGENT_IDENTITY", f"acmetyres-{uuid.uuid4().hex[:8]}")

    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint 
        )
    )