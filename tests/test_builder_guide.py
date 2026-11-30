"""The builder guide in docs/development-notes.md: its example runs as written and passes the leak checks.

The old example counted scheduled departures from the cleaned flights table, which has the
cancelled flights removed. Whether a flight not departed by T will be cancelled is not known
at T, so that count leaked, and the corruption check now varies the cleaned rows to catch it.
"""
import re
import textwrap

import pandas as pd
import pytest

from flightdelay.config import REPO_ROOT
from flightdelay.features.leak import FLIGHT_OUTCOMES, LeakError, assert_no_future_dependence
from tests.fixtures.synthetic import _AIRPORTS, make_synthetic_flights

SECTION = "## Making your feature builder pass the build"

# The example as it was before the raw schedule: the same counts, read from the cleaned flights.
OLD_EXAMPLE = textwrap.dedent('''
    import pandas as pd
    from flightdelay.features.leak import asof_col, known_in_advance

    def build_g3_congestion(targets, flights, T, window_h=3):
        out = pd.DataFrame(index=targets.index)
        w = pd.Timedelta(hours=window_h)
        deps, sched = [], []
        for i, origin in targets["origin"].items():
            here = flights[flights["origin"] == origin]
            deps.append(here["actual_dep_utc"].between(T[i] - w, T[i], inclusive="right").sum())
            sched.append(here["sched_dep_utc"].between(T[i], T[i] + pd.Timedelta(hours=1)).sum())
        out["g3_deps_last3h"], out[asof_col("g3_deps_last3h")] = deps, T
        out["g3_sched_next1h"] = sched
        out[asof_col("g3_sched_next1h")] = known_in_advance(targets.index)
        return out
''')


def _guide_blocks():
    text = (REPO_ROOT / "docs" / "development-notes.md").read_text(encoding="utf-8")
    section = text.split(SECTION, 1)[1].split("\n## ", 1)[0]
    return re.findall(r"```python\n(.*?)```", section, flags=re.S)


def test_guide_has_the_example_and_the_leak_check_snippet():
    example, snippet = _guide_blocks()
    assert "def build_g3_congestion" in example and "G3_AUDIT_ROWS" in example
    assert "assert_no_future_dependence" in snippet


def test_guide_code_runs_as_written():
    """The example builder, then the leak-check snippet, exactly as the notes show them."""
    example, snippet = _guide_blocks()
    namespace = {}
    exec(example, namespace)  # noqa: S102 - our own docs
    exec(snippet, namespace)  # noqa: S102 - raises LeakError if the example leaks


@pytest.mark.parametrize("hours", [6, 1])
def test_old_example_counting_cleaned_flights_fails_the_check(hours):
    namespace = {}
    exec(OLD_EXAMPLE, namespace)  # noqa: S102
    flights = make_synthetic_flights()
    targets = flights.sample(60, random_state=0)
    T = targets["sched_dep_utc"] - pd.Timedelta(hours=hours)
    with pytest.raises(LeakError, match="g3_sched_next1h"):
        assert_no_future_dependence(namespace["build_g3_congestion"], targets, flights, T,
                                    FLIGHT_OUTCOMES, sample=10, tz=_AIRPORTS)
