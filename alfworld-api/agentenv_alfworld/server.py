from fastapi import FastAPI
from .env_wrapper import server
from .model import *

app = FastAPI()


@app.get("/")
def hello():
    return "This is environment AlfWorld."


@app.post("/step")
def step(body: StepRequestBody):
    print("body", body)
    return server.step(body.env_path, body.actions)


@app.post("/reset")
def reset(body: ResetRequestBody):
    print("body", body)
    return server.reset(body.env_path, body.batch_size, body.game, body.world_type)


@app.get("/available_actions")
def get_available_actions(env_path: str):
    return server.get_available_actions(env_path)


@app.get("/observation")
def get_observation(env_path: str):
    return server.get_observation(env_path)


@app.get("/detail")
def get_detailed_info(env_path: str):
    return server.get_detailed_info(env_path)


@app.get("/env_path")
def get_env_path(env_split: str):
    return server.get_env_path(env_split)


@app.post("/close")
def close(body: ResetRequestBody):
    # Reuse ResetRequestBody for env_path
    if server.close(body.env_path):
        return {"status": "closed", "id": body.env_path}
    else:
        return {"error": "Environment not found"}
