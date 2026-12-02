import base64
import binascii
import hashlib
from io import BytesIO
from typing import List, Union

from PIL import Image


def _reject_remote_media_url(source):
    if isinstance(source, str) and source.strip().lower().startswith(
        ("http://", "https://")
    ):
        raise ValueError(
            "Remote HTTP(S) media URLs are not supported; pass a local file path, "
            "data: URI, base64 payload, or predecoded object."
        )


def _load_audio(audio_source):
    if isinstance(audio_source, dict):
        if "url" in audio_source:
            audio_source = audio_source["url"]
        elif "path" in audio_source:
            audio_source = audio_source["path"]
        elif "data" in audio_source:
            raw_data = audio_source["data"]
            _reject_remote_media_url(raw_data)
            if isinstance(raw_data, (bytes, bytearray)):
                audio_data = bytes(raw_data)
            else:
                try:
                    audio_data = base64.b64decode(str(raw_data), validate=True)
                except binascii.Error as exc:
                    raise ValueError("Invalid base64 input_audio data.") from exc
            audio_id = f"input_audio:{hashlib.sha256(audio_data).hexdigest()}"
            return BytesIO(audio_data), audio_id
        else:
            raise ValueError(
                "Unsupported audio payload dict (expected 'url', 'path', or 'data')."
            )

    _reject_remote_media_url(audio_source)
    if isinstance(audio_source, str) and audio_source.startswith("data:audio/"):
        try:
            _, encoded = audio_source.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc

        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc

        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        return BytesIO(audio_data), audio_id

    if isinstance(audio_source, str):
        return audio_source, audio_source

    audio_id = f"predecoded_audio:{id(audio_source)}"
    return audio_source, audio_id


def _load_image(image_source):
    if isinstance(image_source, dict):
        image_source = image_source.get("url", image_source.get("path", image_source))

    _reject_remote_media_url(image_source)
    if isinstance(image_source, Image.Image):
        return image_source.convert("RGB"), f"predecoded_image:{id(image_source)}"

    if isinstance(image_source, str) and image_source.startswith("data:image/"):
        try:
            _, encoded = image_source.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_source).convert("RGB"), image_source


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") in [
                "image_url",
                "image",
                "video_url",
                "audio_url",
                "audio",
                "input_audio",
            ]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                pass
            elif item_type in ("image_url", "image"):
                image_spec = (
                    item["image_url"]
                    if "image_url" in item
                    else item.get("image", item.get("url", item.get("path")))
                )
                image, image_id = _load_image(image_spec)
                images.append(image)
                image_urls.append(image_id)
            elif item_type == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item_type in ("audio_url", "audio", "input_audio"):
                if "audio_url" in item:
                    audio_spec = item["audio_url"]
                elif "audio" in item:
                    audio_spec = item["audio"]
                elif "input_audio" in item:
                    audio_spec = item["input_audio"]
                else:
                    audio_spec = item.get("url", item.get("path"))
                audio, audio_id = _load_audio(audio_spec)
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError(
                    f"Unsupported multimodal content type: {item_type}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
