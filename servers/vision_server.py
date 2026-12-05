"""vision-server (MCP SDK v2, stdio). Wraps Person A's ml/vision.py. Run:  python -m servers.vision_server

The model is imported on the first call (then stays loaded for the life of the server).
Failures (unreadable image, missing model…) are returned as MCP tool errors (ToolError), which
the image agent turns into image_result.error (contract §4): the server itself never crashes.
"""
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from pydantic import BaseModel, ConfigDict

from contracts import ImageFinding, VisionPrediction, heatmap_path, label_slug

mcp = MCPServer("vision-server", instructions="Chest X-ray findings (DenseNet-121) and Grad-CAM heatmaps.")


def _vision():
    from ml import vision                      # Person A's module; loads DenseNet once
    return vision


@mcp.tool()
def classify_image(image_path: str) -> VisionPrediction:
    """Calibrated probabilities for the supported chest X-ray findings."""
    try:
        return VisionPrediction.model_validate(_vision().predict(image_path))
    except Exception as e:                     # noqa: BLE001
        raise ToolError(f"classify_image failed: {type(e).__name__}: {e}") from e


@mcp.tool()
def gradcam(image_path: str, label: str, case_id: str) -> str:
    """Write the Grad-CAM overlay for `label` and return its path (outputs/<case_id>/cam_<label>.png)."""
    try:
        return _vision().gradcam(image_path, label, heatmap_path(case_id, label))
    except Exception as e:                     # noqa: BLE001
        raise ToolError(f"gradcam failed: {type(e).__name__}: {e}") from e


# ------------------------------------------------------------------ second opinion (Ahmed's NIH model)
class NihPrediction(BaseModel):
    """Like VisionPrediction, but with the NIH model's own 5 classes. Shown in the app only:
    it never reaches fusion, the critic or the report (its classes are not the contract's)."""
    model_config = ConfigDict(extra="forbid")
    findings: list[ImageFinding]
    model: str


def nih_heatmap_path(case_id: str, label: str) -> str:
    return f"outputs/{case_id}/nih_cam_{label_slug(label)}.png"


@mcp.tool()
def classify_image_nih(image_path: str) -> NihPrediction:
    """Second opinion: probabilities from Ahmed's ResNet-18 trained on NIH ChestX-ray14."""
    try:
        from ml.vision_nih import predict_nih
        return NihPrediction.model_validate(predict_nih(image_path))
    except Exception as e:                     # noqa: BLE001
        raise ToolError(f"classify_image_nih failed: {type(e).__name__}: {e}") from e


@mcp.tool()
def gradcam_nih(image_path: str, label: str, case_id: str) -> str:
    """Grad-CAM of the NIH model for one of its classes (outputs/<case_id>/nih_cam_<label>.png)."""
    try:
        from ml.vision_nih import gradcam_nih as _cam
        return _cam(image_path, label, nih_heatmap_path(case_id, label))
    except Exception as e:                     # noqa: BLE001
        raise ToolError(f"gradcam_nih failed: {type(e).__name__}: {e}") from e


if __name__ == "__main__":
    mcp.run(transport="stdio")
