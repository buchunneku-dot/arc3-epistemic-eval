"""Registry for the original 64x64 multi-level benchmark games."""
from __future__ import annotations

from .games_a import LatchRelay, OverlayCrate, PaintStamp, PrismBeam, ShadowPair
from .games_b import CipherLock, DockPlug, ParityDial, RuleFilter, SignalBridge
from .games_c import DriftSurvey, GlacierRun, LeapMolt, SluiceRow, Sporefront
from .games_d import Counterpoise, FoldArchive, MoonFerry, TidalShoals, Twinroot

GAME_CLASSES = (
    LatchRelay,
    PrismBeam,
    ShadowPair,
    OverlayCrate,
    PaintStamp,
    ParityDial,
    CipherLock,
    SignalBridge,
    RuleFilter,
    DockPlug,
    GlacierRun,
    SluiceRow,
    LeapMolt,
    Sporefront,
    DriftSurvey,
    TidalShoals,
    Counterpoise,
    Twinroot,
    FoldArchive,
    MoonFerry,
)

GAME_BY_ID = {cls.game_id: cls for cls in GAME_CLASSES}


def list_games() -> list[dict]:
    return [
        {
            "id": cls.game_id,
            "title": cls.title,
            "levels": cls.num_levels,
            "available_actions": list(cls.available_actions),
            "tags": list(cls.tags),
        }
        for cls in GAME_CLASSES
    ]


def make_game(game_id: str, seed: int = 0):
    if game_id not in GAME_BY_ID:
        raise KeyError(f"Unknown game_id: {game_id!r}")
    return GAME_BY_ID[game_id](seed=seed)
