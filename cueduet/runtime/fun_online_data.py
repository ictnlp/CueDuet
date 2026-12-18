from __future__ import annotations
from typing import Any
from cueduet.runtime.fun_collator import FunLSOPDCollator


class FunS2SCosyLSOPDCollator(FunLSOPDCollator):
    """Keep the text LS views and expose optional CosyVoice3 style strings."""

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        result = super().__call__(rows)
        result["speech_style_instructions"] = [
            str(row.get("speech_style_instruction") or "") for row in rows
        ]
        return result
