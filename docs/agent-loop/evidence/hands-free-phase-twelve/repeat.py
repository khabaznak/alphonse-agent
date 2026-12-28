"""Rehearse a superseded request with an explicit request to repeat its independent answer."""
from pathlib import Path
import runpy
from unittest.mock import patch

from alphonse.agent_v2.evaluation import dojo_reminder_correction as probe

if __name__ == '__main__':
    runner = Path(__file__).resolve().parent.parent / 'hands-free-phase-eleven' / 'correction_boundaries.py'
    with patch.object(probe, 'REVERSE', probe.REVERSE + ' Y repíteme el resultado de siete por ocho, por favor.'):
        runpy.run_path(str(runner), run_name='__main__')
