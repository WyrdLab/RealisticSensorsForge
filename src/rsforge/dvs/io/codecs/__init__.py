"""
Pluggable codec registry for DVS event data formats.

Codecs handle reading/writing specific binary or text event formats.
Auto-detection tries extension match first, then magic bytes probing,
then content-based probing via each codec's can_detect() method.

Usage:
    from rsforge.dvs.io.codecs import detect_codec, get_codec, list_codecs
    
    # Auto-detect and load
    codec = detect_codec(Path("recording.raw"))
    batch = codec.load_file(Path("recording.raw"))
    
    # Get by name
    codec = get_codec("prophesee_raw")
    
    # List available
    for name, info in list_codecs().items():
        print(f"{name}: {info.extensions}")
"""

from pathlib import Path
from typing import Dict, Optional

from rsforge.dvs.io.codecs.base import BaseCodec, CodecInfo


# Global codec registry
_CODECS: Dict[str, BaseCodec] = {}


def register_codec(codec: BaseCodec) -> None:
    """Register a codec under its ``codec_info.name``, replacing any of that name.

    Parameters
    ----------
    codec : BaseCodec
        The codec instance.
    """
    _CODECS[codec.codec_info.name] = codec


def get_codec(name: str) -> BaseCodec:
    """Return the registered codec of a name (built-ins registered first).

    Parameters
    ----------
    name : str
        ``csv``, ``dvs2``, ``prophesee_evt2``, ``prophesee_raw``, or a name
        registered since.

    Returns
    -------
    BaseCodec
        The codec.

    Raises
    ------
    KeyError
        If no codec has that name; the message lists the available ones.
    """
    _ensure_builtins()
    if name not in _CODECS:
        available = ", ".join(_CODECS.keys())
        raise KeyError(f"Unknown codec: {name}. Available: {available}")
    return _CODECS[name]


def detect_codec(path: Path) -> Optional[BaseCodec]:
    """Find the codec for a file (built-ins registered first).

    Pass 1: a codec claiming the extension. Pass 2: a codec whose magic
    bytes match the file's first bytes (an unreadable file skips the pass).
    Pass 3: the first codec whose ``can_detect`` accepts it (content probing
    for headerless EVT2). Codecs are tried in registration order.

    Parameters
    ----------
    path : Path
        The file (a string works too).

    Returns
    -------
    Optional[BaseCodec]
        The codec, or None when none matches.
    """
    _ensure_builtins()
    path = Path(path)
    
    # Pass 1: extension match
    ext = path.suffix.lower()
    for codec in _CODECS.values():
        if ext in codec.codec_info.extensions:
            return codec
    
    # Pass 2: magic bytes probing
    for codec in _CODECS.values():
        info = codec.codec_info
        if info.magic_bytes is not None:
            try:
                with open(path, 'rb') as f:
                    if info.magic_offset > 0:
                        f.seek(info.magic_offset)
                    magic = f.read(len(info.magic_bytes))
                    if magic == info.magic_bytes:
                        return codec
            except (OSError, IOError):
                continue
    
    # Pass 3: content-based probing (for headerless formats like EVT2)
    for codec in _CODECS.values():
        if codec.can_detect(path):
            return codec
    
    return None


def list_codecs() -> Dict[str, CodecInfo]:
    """Return every registered codec's metadata (built-ins registered first).

    Returns
    -------
    Dict[str, CodecInfo]
        Codec name to its CodecInfo, in registration order.
    """
    _ensure_builtins()
    return {name: codec.codec_info for name, codec in _CODECS.items()}


# -- Built-in codec registration --

_builtins_loaded = False


def _ensure_builtins():
    """Lazily register built-in codecs on first access."""
    global _builtins_loaded
    if _builtins_loaded:
        return
    _builtins_loaded = True
    
    from rsforge.dvs.io.codecs.csv_codec import CSVCodec
    from rsforge.dvs.io.codecs.dvs2_codec import DVS2Codec
    from rsforge.dvs.io.codecs.prophesee_evt2 import PropheseeEVT2Codec
    from rsforge.dvs.io.codecs.prophesee_raw import PropheseeRAWCodec
    
    register_codec(CSVCodec())
    register_codec(DVS2Codec())
    register_codec(PropheseeEVT2Codec())
    register_codec(PropheseeRAWCodec())


__all__ = [
    "BaseCodec",
    "CodecInfo",
    "register_codec",
    "get_codec",
    "detect_codec",
    "list_codecs",
]
