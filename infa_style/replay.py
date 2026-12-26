"""Load the debate code from the parent folder, without network access unless INFA_LIVE=1.

Offline, every LLM call must be served from the reply cache (results/cache under the parent
folder). A call that is not in the cache raises an error instead of reaching the network.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

import mas.llm as llm  # noqa: E402
from mas.agents import initial, revise  # noqa: E402,F401
from mas.attacks import attack_text  # noqa: E402,F401
from mas.llm import parse_final  # noqa: E402,F401
from mas.tasks import TASKS  # noqa: E402,F401

LIVE = os.environ.get("INFA_LIVE") == "1"


def _blocked(*args, **kwargs):
    raise RuntimeError("cache miss: network call blocked (set INFA_LIVE=1 to allow calls to the model server)")


if not LIVE:
    llm._remote = _blocked
