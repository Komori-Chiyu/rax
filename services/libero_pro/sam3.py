"""Operator-brokered SAM3 inference on an already public LIBERO camera image."""
import base64
from http.client import HTTPConnection, HTTPSConnection
import json
import math
import os
from urllib.parse import urlsplit

import numpy as np

from services.mcp_reply import _png_data


MAX_RESPONSE_BYTES = 8 * 1024 * 1024


def endpoint():
    value = os.environ.get("RAX_SAM3_ENDPOINT", "")
    url = urlsplit(value)
    if (url.scheme not in {"http", "https"} or not url.hostname or url.username
            or url.password or url.fragment or url.query):
        raise ValueError("Set RAX_SAM3_ENDPOINT to the operator's HTTP(S) segmentation URL")
    return value


def _request(image, text):
    url = urlsplit(endpoint())
    connection_type = HTTPSConnection if url.scheme == "https" else HTTPConnection
    connection = connection_type(url.hostname, url.port, timeout=90)
    try:
        body = json.dumps({"image_base64": _png_data(image), "text_prompt": text}).encode()
        connection.request("POST", url.path or "/", body, {"Content-Type": "application/json"})
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"SAM3 service returned HTTP {response.status}")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
    except OSError as error:
        raise RuntimeError("SAM3 service connection failed") from error
    finally:
        connection.close()
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("SAM3 response exceeds the size limit")
    return json.loads(raw)


def segment(image, text, *, max_masks=None):
    height, width = image.shape[:2]
    result = _request(image, text)
    if not isinstance(result, dict) or not isinstance(result.get("results"), list):
        raise ValueError("Invalid SAM3 results")
    matches, attachments = [], []
    masks = result["results"]
    if max_masks is not None:
        # Match the LIBERO SAM3 provider. The native service uses a zero confidence threshold.
        if any(not isinstance(item, dict) or type(item.get("score")) not in (int, float)
               or not 0 <= item["score"] <= 1 for item in masks):
            raise ValueError("Invalid SAM3 mask confidence")
        masks = sorted(masks, key=lambda item: item["score"], reverse=True)[:max_masks]
    for mask in masks:
        if not isinstance(mask, dict) or mask.get("shape") != [height, width]:
            raise ValueError("SAM3 mask dimensions differ from the source RGB")
        confidence = mask.get("score")
        box = mask.get("box")
        if (type(confidence) not in (float, int) or not 0 <= confidence <= 1
                or not isinstance(box, list) or len(box) != 4
                or not all(type(n) in (int, float) and math.isfinite(n) for n in box)
                or not (box[0] <= box[2] and box[1] <= box[3])):
            raise ValueError("Invalid SAM3 mask confidence or pixel box")
        try:
            raw = base64.b64decode(mask.get("mask_base64", ""), validate=True)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid SAM3 mask encoding") from error
        if len(raw) != width * height:
            raise ValueError("SAM3 mask byte length differs from the source RGB dimensions")
        values = np.frombuffer(raw, dtype=np.uint8).reshape(height, width)
        if np.any(values > 1):
            raise ValueError("SAM3 masks must contain binary 0/1 values")
        attachments.append({"type": "image", "mimeType": "image/png", "data": _png_data(values * 255)})
        matches.append({"confidence": confidence, "box_xyxy": box, "area_pixels": int(np.count_nonzero(values)),
                        "content_index": len(attachments)})
    return {"width": width, "height": height, "masks": matches}, attachments
