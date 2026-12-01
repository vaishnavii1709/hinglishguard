"""HinglishGuard: prompt injection and jailbreak detection for Hindi, Roman Hindi and Hinglish."""
from .guard import HinglishGuard, detect_script

__all__ = ["HinglishGuard", "detect_script"]
__version__ = "0.1.0"
