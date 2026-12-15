from dataclasses import dataclass
from typing import Dict

from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter


@dataclass(frozen=True)
class BenchmarkScenarioFilter(ScenarioFilter):
    """
    Inherits from ScenarioFilter and adds the modifications to the scenarios as well as a list of valid tokens
    """
    modifications: Dict = None

