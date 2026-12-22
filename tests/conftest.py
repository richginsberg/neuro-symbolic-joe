import json
from pathlib import Path

import pytest

from hpu import HPU

SEED = Path(__file__).resolve().parent.parent / "data" / "seed_plan.json"


@pytest.fixture
def doc():
    return json.loads(SEED.read_text())


@pytest.fixture
def hpu(doc):
    return HPU.from_document(doc)


def flagged(findings):
    return {f["subject"] for f in findings}


def by_rule(report, node, rule):
    return [f for f in report.findings if f["subject"] == node and f["rule"] == rule]
