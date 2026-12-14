"""ASGI entry point. Models are loaded once during application lifespan."""
from hangul_verifier.api import create_app

app = create_app()
