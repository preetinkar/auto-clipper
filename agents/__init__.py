"""Auto Clipper agents."""

from agents.analyst import run_analyst
from agents.campaign_scout import (
    CampaignBrief,
    CampaignScout,
    Task,
    distribute,
    mark_campaign_processed,
)
from agents.editor import run_editor
from agents.source_resolver import mark_video_processed, resolve_source_video

__all__ = [
    "CampaignBrief",
    "CampaignScout",
    "Task",
    "distribute",
    "mark_campaign_processed",
    "mark_video_processed",
    "resolve_source_video",
    "run_analyst",
    "run_editor",
]