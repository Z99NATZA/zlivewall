"""Bianca's asset locations and source coordinate system."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / 'assets' / 'bianca_03.png'
LAYERS = ROOT / 'layers'
WIDTH, HEIGHT = 1672, 941
PADDING = 36
FPS = 60
DURATION = 12.8
PIECES = (
    'rear-hair', 'right-lock', 'cloak', 'underarm-cloth', 'left-lock-high', 'left-lock-mid',
    'left-lock-low', 'torso', 'raised-arm', 'head', 'chest-lock', 'crown', 'reaching-arm',
    'front-lock', 'bird-front',
)

CROWN_TIP = (628, 242, 716, 292)
CROWN_ARM_CONTACT = (625, 224, 705, 295)
