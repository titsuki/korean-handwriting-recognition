"""ASGI entry point and original image-only recognition helpers."""
from hangul_verifier.api import create_app
from hangul_verifier.recognition import (
    MobileNetMultiHead,
    combine_hangul,
    decompose_hangul_char,
    load_recognizer,
    preprocess_image,
)

app = create_app()


def predict_hangul_parts(image):
    """Allow direct Python inference outside the ASGI lifespan as well."""
    if not hasattr(app.state, "recognizer"):
        app.state.recognizer = load_recognizer()
    if app.state.recognizer is None:
        raise RuntimeError("認識モデルを利用できません。")
    return app.state.recognizer.predict_hangul_parts(image)
