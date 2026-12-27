import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from nuplan._fast.config import is_fast_enabled
from nuplan._fast.sqlite import discover_scenarios_grouped_fast
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.database.nuplan_db.nuplan_scenario_queries import get_scenarios_from_db
from nuplan.planning.scenario_builder.abstract_scenario import AbstractScenario
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import (
    NuPlanScenarioBuilder,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_filter_utils import (
    ScenarioDict,
    scenario_dict_to_list,
)
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import (
    DEFAULT_SCENARIO_NAME,
    ScenarioExtractionInfo,
    ScenarioMapping,
    absolute_path_to_log_name,
    download_file_if_necessary,
)
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.utils.multithreading.worker_utils import WorkerPool, worker_map
from omegaconf import OmegaConf

from interplan.planning.scenario_builder.nuplan_db.modified_nuplan_scenario import (
    ModifiedNuPlanScenario,
)
from interplan.planning.scenario_builder.scenario_utils import (
    ModificationsSerializableDictionary as ModDict,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GetScenariosFromDbFileParams:
    """
    A convenience class for holding all the parameters to get_scenarios_from_log_file
    """

    # The root folder for the db file (e.g. "/data/sets/nuplan")
    data_root: str

    # The absolute path log file to query
    # e.g. /data/sets/nuplan-v1.1/splits/mini/2021.10.11.08.31.07_veh-50_01750_01948.db
    log_file_absolute_path: str

    # Whether to expand multi-sample scenarios to multiple single-sample scenarios
    expand_scenarios: bool

    # The root directory for maps (e.g. "/data/sets/nuplan/maps")
    map_root: str

    # The map version to load (e.g. "1.0")
    map_version: str

    # The ScenarioMapping to pass to the constructed scenarios.
    scenario_mapping: ScenarioMapping

    # The ego vehicle parameters to pass to the constructed scenarios.
    vehicle_parameters: VehicleParameters

    # If provided, the tokens on which to filter.
    filter_tokens: Optional[List[str]]

    # If provided, the scenario types on which to filter.
    filter_types: Optional[List[str]]

    # If provided, the map names on which to filter (e.g. "[us-nv-las-vegas-strip, us-ma-boston]")
    filter_map_names: Optional[List[str]]

    # The root directory for sensor blobs (e.g. "/data/sets/nuplan/nuplan-v1.1/sensor_blobs")
    sensor_root: str

    # If provided, whether to remove scenarios without a valid mission goal.
    remove_invalid_goals: bool = False

    # If provided, the scenario will contain camera data on the anchor lidar_pc.
    include_cameras: bool = False

    # Verbosity, provides download progression
    verbose: bool = False

    # Modifications done to the original NuPlan scenarios
    modifications: dict = None


class NuPlanModifiedScenarioBuilder(NuPlanScenarioBuilder):
    """Builder class for constructing modified nuPlan scenarios for training and simulation."""

    def get_scenarios(
        self, scenario_filter: ScenarioFilter, worker: WorkerPool
    ) -> List[AbstractScenario]:
        """Implemented. See interface."""
        # Create scenario dictionary and series of filters to apply
        scenario_dict = self._create_scenarios(scenario_filter, worker)
        filter_wrappers = self._create_filter_wrappers(scenario_filter, worker)

        # Apply filtering strategy sequentially to the scenario dictionary
        for filter_wrapper in filter_wrappers:
            scenario_dict = filter_wrapper.run(scenario_dict)

        scenario_list = scenario_dict_to_list(scenario_dict, shuffle=scenario_filter.shuffle)  # type: ignore

        return scenario_list

    def _create_scenarios(
        self, scenario_filter: ScenarioFilter, worker: WorkerPool
    ) -> ScenarioDict:
        """
        Creates a scenario dictionary with scenario type as key and list of scenarios for each type.
        :param scenario_filter: Structure that contains scenario filtering instructions.
        :param worker: Worker pool for concurrent scenario processing.
        :return: Constructed scenario dictionary.
        """
        allowable_log_names = (
            set(scenario_filter.log_names)
            if scenario_filter.log_names is not None
            else None
        )

        raw_modifications = scenario_filter.modifications
        fast_mode = is_fast_enabled()
        if fast_mode and OmegaConf.is_config(raw_modifications):
            raw_modifications = OmegaConf.to_container(raw_modifications, resolve=True)

        scenario_specifics_list = raw_modifications["scenario_specifics"]
        assert len(scenario_specifics_list) == len(
            scenario_filter.scenario_tokens
        ), (
            "len(scenario_filter.scenario_tokens) == len(scenario_builder.modifications.scenario_specifics) "
            + "should be true if nuplan_modifications is being used as the Scenario Builder"
        )

        full_details_dict = raw_modifications.get("modification_details_dictionary") if fast_mode else None
        base_mod_items = [
            (k, v)
            for k, v in raw_modifications.items()
            if k != "scenario_specifics" and (not fast_mode or k != "modification_details_dictionary")
        ]

        scenarios_modifications_dict = {}

        for idx, specifics in enumerate(scenario_specifics_list):
            tok_key = f"{scenario_filter.scenario_tokens[idx]}"
            pruned_details = (
                {tok_key: full_details_dict[tok_key]}
                if (fast_mode and isinstance(full_details_dict, dict) and tok_key in full_details_dict)
                else ({} if (fast_mode and isinstance(full_details_dict, dict)) else None)
            )
            tok_list = scenarios_modifications_dict.get(tok_key)
            if tok_list is None:
                tok_list = []
                scenarios_modifications_dict[tok_key] = tok_list
            for scenario_specific_mod in specifics:
                # Create a dictionary with the modifications of a single scenario
                modifications_dict = ModDict({})
                d = modifications_dict.dictionary
                for k, v in base_mod_items:
                    d[k] = v
                if pruned_details is not None:
                    d["modification_details_dictionary"] = pruned_details
                modifications_dict.add_scenario_specifics(scenario_specific_mod)
                tok_list.append(modifications_dict)

        log_files = [
            log_file
            for log_file in self._db_files
            if (allowable_log_names is None)
            or (absolute_path_to_log_name(log_file) in allowable_log_names)
        ]

        if len(log_files) == 0:
            logger.warning(
                "No log files found! This may mean that you need to set your environment, "
                "or that all of your log files got filtered out on this worker."
            )
            return {}

        if (
            fast_mode
            and worker_map is _ORIG_WORKER_MAP
            and get_scenarios_from_log_file is _ORIG_GET_SCENARIOS_FROM_LOG_FILE
            and all(os.path.isfile(lf) for lf in log_files)
        ):
            abs_log_files = [os.path.abspath(lf) for lf in log_files]
            n_files = len(abs_log_files)
            worker_threads = max(1, int(worker.number_of_threads)) if worker is not None else 1
            io_cap = min(24, max(1, n_files // 2)) if n_files >= 8 else n_files
            n_threads = min(worker_threads, io_cap)
            raw_dict = discover_scenarios_grouped_fast(
                abs_log_files,
                scenario_filter.scenario_tokens,
                scenario_filter.scenario_types,
                scenario_filter.map_names,
                include_invalid_mission_goals=not scenario_filter.remove_invalid_goals,
                include_cameras=self._include_cameras,
                num_threads=n_threads,
                default_scenario_name=DEFAULT_SCENARIO_NAME,
                equisample_per_type=0,
            )
            if raw_dict is not None:
                flat_rows = []
                for entries in raw_dict.values():
                    flat_rows.extend(entries)
                flat_rows.sort(key=lambda r: (r[0], r[2], r[1]))
                seen_db_tok = set()
                dedup_rows = []
                for row_entry in flat_rows:
                    row_key = (row_entry[0], row_entry[1])
                    if row_key not in seen_db_tok:
                        seen_db_tok.add(row_key)
                        dedup_rows.append(row_entry)
                flat_rows = dedup_rows

                scenario_dict: ScenarioDict = {}
                log_name_cache: Dict[int, str] = {}
                ext_info_cache: Dict[str, Optional[ScenarioExtractionInfo]] = {}
                expand = scenario_filter.expand_scenarios
                from_disc = ModifiedNuPlanScenario._from_discovered
                for db_idx, tok_hex, ts, map_name in flat_rows:
                    lf = log_files[db_idx]
                    ln = log_name_cache.get(db_idx)
                    if ln is None:
                        ln = absolute_path_to_log_name(lf)
                        log_name_cache[db_idx] = ln
                    modifications = scenarios_modifications_dict[tok_hex]
                    for modification in modifications:
                        d_mod = modification.dictionary
                        special_scenario_number = d_mod.get("special_scenario")
                        traffic_density = d_mod.get("density")
                        if special_scenario_number:
                            scenario_type = d_mod["modification_details_dictionary"][tok_hex][
                                "special_scenario"
                            ][special_scenario_number]["type"]
                        elif traffic_density:
                            scenario_type = (
                                f"{ModDict.density_modification_character_to_command[traffic_density]}"
                                "_traffic_density"
                            )
                        else:
                            scenario_type = "standard_modified_nuplan_scenario"

                        if scenario_type not in scenario_dict:
                            scenario_dict[scenario_type] = []

                        if scenario_type not in ext_info_cache:
                            base_info = (
                                None
                                if expand
                                else self._scenario_mapping.get_extraction_info(scenario_type)
                            )
                            if base_info:
                                ext_info = ScenarioExtractionInfo(
                                    scenario_name=base_info.scenario_name,
                                    scenario_duration=30.0,
                                    extraction_offset=base_info.extraction_offset,
                                    subsample_ratio=base_info.subsample_ratio,
                                )
                            else:
                                ext_info = None
                            ext_info_cache[scenario_type] = ext_info
                        extraction_info = ext_info_cache[scenario_type]

                        scenario_dict[scenario_type].append(
                            from_disc(
                                data_root=self._data_root,
                                log_file_load_path=lf,
                                resolved_log_file=lf,
                                log_name=ln,
                                initial_lidar_token=tok_hex,
                                initial_lidar_timestamp=ts,
                                scenario_type=scenario_type,
                                map_root=self._map_root,
                                map_version=self._map_version,
                                map_name=map_name,
                                scenario_extraction_info=extraction_info,
                                ego_vehicle_parameters=self._vehicle_parameters,
                                sensor_root=self._sensor_root,
                                modification=modification,
                                lazy_init=True,
                            )
                        )
                return scenario_dict

        map_parameters = [
            GetScenariosFromDbFileParams(
                data_root=self._data_root,
                log_file_absolute_path=log_file,
                expand_scenarios=scenario_filter.expand_scenarios,
                map_root=self._map_root,
                map_version=self._map_version,
                scenario_mapping=self._scenario_mapping,
                vehicle_parameters=self._vehicle_parameters,
                filter_tokens=scenario_filter.scenario_tokens,
                filter_types=scenario_filter.scenario_types,
                filter_map_names=scenario_filter.map_names,
                remove_invalid_goals=scenario_filter.remove_invalid_goals,
                sensor_root=self._sensor_root,
                include_cameras=self._include_cameras,
                verbose=self._verbose,
                modifications=scenarios_modifications_dict,
            )
            for log_file in log_files
        ]

        dicts = worker_map(worker, get_scenarios_from_log_file, map_parameters)

        return self._aggregate_dicts(dicts)


def get_scenarios_from_log_file(
    parameters: List[GetScenariosFromDbFileParams],
) -> List[ScenarioDict]:
    """
    Gets all scenarios from a log file that match the provided parameters.
    :param parameters: The parameters to use for scenario extraction.
    :return: The extracted scenarios.
    """
    output_dict: ScenarioDict = {}
    for parameter in parameters:
        this_dict = get_scenarios_from_db_file(parameter)

        for key in this_dict:
            if key not in output_dict:
                output_dict[key] = this_dict[key]
            else:
                output_dict[key] += this_dict[key]

    return [output_dict]


def get_scenarios_from_db_file(params: GetScenariosFromDbFileParams) -> ScenarioDict:
    """
    Gets all of the scenarios present in a single sqlite db file that match the provided filter parameters.
    :param params: The filter parameters to use.
    :return: A ScenarioDict containing the relevant scenarios.
    """
    local_log_file_absolute_path = download_file_if_necessary(
        params.data_root, params.log_file_absolute_path, params.verbose
    )

    scenario_dict: ScenarioDict = {}
    for row in get_scenarios_from_db(
        local_log_file_absolute_path,
        params.filter_tokens,
        params.filter_types,
        params.filter_map_names,
        not params.remove_invalid_goals,
        params.include_cameras,
    ):
        modifications = params.modifications[f"{row['token'].hex()}"]
        for modification in modifications:
            # Get Scenario Type
            special_scenario_number = modification.dictionary.get("special_scenario")
            traffic_density = modification.dictionary.get("density")
            if special_scenario_number:
                scenario_type = modification.dictionary[
                    "modification_details_dictionary"
                ][row["token"].hex()]["special_scenario"][special_scenario_number][
                    "type"
                ]
            elif traffic_density:
                scenario_type = f"{ModDict.density_modification_character_to_command[traffic_density]}_traffic_density"
            else:
                scenario_type = "standard_modified_nuplan_scenario"

            if scenario_type not in scenario_dict:
                scenario_dict[scenario_type] = []

            # Get Extraction Info
            extraction_info = (
                None
                if params.expand_scenarios
                else params.scenario_mapping.get_extraction_info(scenario_type)
            )

            if extraction_info:
                extraction_info = ScenarioExtractionInfo(
                    scenario_name=extraction_info.scenario_name,
                    scenario_duration=30.0,  # All modified scenarios will be 30 seconds long
                    extraction_offset=extraction_info.extraction_offset,
                    subsample_ratio=extraction_info.subsample_ratio,
                )

            scenario_dict[scenario_type].append(
                ModifiedNuPlanScenario(
                    data_root=params.data_root,
                    log_file_load_path=params.log_file_absolute_path,
                    initial_lidar_token=row["token"].hex(),
                    initial_lidar_timestamp=row["timestamp"],
                    scenario_type=scenario_type,
                    map_root=params.map_root,
                    map_version=params.map_version,
                    map_name=row["map_name"],
                    scenario_extraction_info=extraction_info,
                    ego_vehicle_parameters=params.vehicle_parameters,
                    sensor_root=params.sensor_root,
                    modification=modification,
                )
            )

    return scenario_dict


_ORIG_WORKER_MAP = worker_map
_ORIG_GET_SCENARIOS_FROM_LOG_FILE = get_scenarios_from_log_file
