from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas
from nuplan._fast.config import is_fast_enabled
from nuplan.common.utils.s3_utils import is_s3_path
from nuplan.planning.metrics.aggregator.weighted_average_metric_aggregator import WeightedAverageMetricAggregator
from nuplan.planning.metrics.metric_dataframe import MetricStatisticsDataFrame

try:
    import pyarrow as _pa
    import pyarrow.parquet as _pq
except Exception:  # pragma: no cover
    _pa = None
    _pq = None

_EXCLUDED_SCENARIO_COLUMNS = frozenset(
    ('log_name', 'planner_name', 'aggregator_type', 'scenario_type', 'num_scenarios', 'score')
)

logger = logging.getLogger(__name__)
metric_aggregator_dict_column = Dict[str, Dict[str, Any]]


def _col_to_list(arr: Any) -> List[Any]:
    """Fast Arrow-direct column extraction bypassing pandas ArrowStringArray.tolist() dtype inference."""
    pa_arr = getattr(arr, "_pa_array", None)
    if pa_arr is not None:
        return pa_arr.to_pylist()
    return arr.tolist()


class InterplanWeightedAverageMetricAggregator(WeightedAverageMetricAggregator):
    """Metric aggregator by implementing weighted sum."""

    _PARQUET_COLUMNS = (
        "metric_statistics_name",
        "scenario_name",
        "scenario_type",
        "log_name",
        "planner_name",
        "metric_score",
    )

    def __init__(
        self,
        name: str,
        metric_weights: Dict[str, float],
        file_name: str,
        aggregator_save_path: Path,
        multiple_metrics: List[str],
        scenario_type_weights: Dict[str, int],
        challenge_name: Optional[str] = None,
    ):
        super().__init__(name, metric_weights, file_name, aggregator_save_path, multiple_metrics, challenge_name)
        self.scenario_type_weights = scenario_type_weights
        self._pending_agg_columns: Optional[Dict[str, List[Any]]] = None

    @property
    def aggregated_metric_dataframe(self) -> Optional[pandas.DataFrame]:
        """Return the aggregated metric dataframe (materialized lazily in fast mode)."""
        if self._aggregated_metric_dataframe is None and self._pending_agg_columns is not None:
            self._aggregated_metric_dataframe = pandas.DataFrame(data=self._pending_agg_columns)
        return self._aggregated_metric_dataframe

    @property
    def final_metric_score(self) -> Optional[float]:
        """Return the final metric score."""
        if self._aggregated_metric_dataframe is not None:
            return self._aggregated_metric_dataframe.iloc[-1, -1]  # type: ignore
        if self._pending_agg_columns is not None:
            score_col = self._pending_agg_columns.get('score')
            if score_col:
                return score_col[-1]
        return super().final_metric_score

    def _group_scenario_type_metric(
        self, scenario_metric_columns: metric_aggregator_dict_column
    ) -> metric_aggregator_dict_column:
        """Group scenario-type metrics consistently across fast/slow modes, tracking valid counts and filtering NaN."""
        by_type: Dict[str, Dict[str, List[Any]]] = {}
        for columns in scenario_metric_columns.values():
            stype = columns['scenario_type']
            bucket = by_type.get(stype)
            if bucket is None:
                bucket = {k: [v] for k, v in columns.items()}
                by_type[stype] = bucket
            else:
                for k, v in columns.items():
                    bucket[k].append(v)

        total_scenarios = len(scenario_metric_columns)
        result: metric_aggregator_dict_column = {}
        valid_counts: Dict[Tuple[str, str], int] = {}
        for stype, cols in by_type.items():
            out_row: Dict[str, Any] = {}
            for key, values in cols.items():
                if key == 'scenario_type':
                    out_row[key] = values[0]
                elif key == 'log_name':
                    out_row[key] = None
                elif key == 'planner_name' or key == 'aggregator_type':
                    out_row[key] = values[0]
                elif key == 'num_scenarios':
                    out_row[key] = len(values)
                else:
                    avail = [
                        v
                        for v in values
                        if v is not None and not (isinstance(v, float) and math.isnan(v))
                    ]
                    if not avail:
                        out_row[key] = None
                        valid_counts[(stype, key)] = 0
                    else:
                        valid_counts[(stype, key)] = len(avail)
                        total_v = float(np.sum(np.asarray(avail, dtype=np.float64)))
                        if key == 'score':
                            out_row[key] = total_v / len(avail) if total_scenarios else 0.0
                        else:
                            out_row[key] = total_v
            result[stype] = out_row
        self._last_type_valid_counts = (id(result), valid_counts)
        return result

    def _group_final_score_metric(
        self,
        scenario_type_metric_columns: metric_aggregator_dict_column,
    ) -> metric_aggregator_dict_column:
        """
        Compute a final score based on a group of scenario types.
        :param scenario_type_metric_columns: Scenario type metric columns in the format of {scenario_type:
        {metric_column: value}}.
        :return A dictionary of final score in the format of {'final_score': {metric_column: value}}.
        """
        # Transform to final_score: {}
        final_score_dicts: metric_aggregator_dict_column = defaultdict(lambda: defaultdict(list))
        for scenario_type, columns in scenario_type_metric_columns.items():
            for column_key, column_value in columns.items():
                final_score_dicts['final_score'][column_key].append(column_value)

        final_score_metric_columns: metric_aggregator_dict_column = defaultdict(lambda: defaultdict())
        total_scenarios = sum(final_score_dicts['final_score']['num_scenarios'])
        scenario_types = final_score_dicts['final_score']['scenario_type']
        scenario_numbers = final_score_dicts['final_score']['num_scenarios']
        last_vc = getattr(self, "_last_type_valid_counts", None)
        valid_counts: Optional[Dict[Tuple[str, str], int]] = (
            last_vc[1] if (last_vc is not None and last_vc[0] == id(scenario_type_metric_columns)) else None
        )

        # Column get only first index value
        common_columns = ['planner_name', 'aggregator_type']
        for final_score_column_name, columns in final_score_dicts.items():
            for key, values in columns.items():
                if key == 'scenario_type':
                    final_score_metric_columns[final_score_column_name][key] = 'final_score'
                elif key == 'log_name':
                    final_score_metric_columns[final_score_column_name][key] = None
                elif key in common_columns:
                    final_score_metric_columns[final_score_column_name][key] = values[0]
                elif key == 'num_scenarios':
                    final_score_metric_columns[final_score_column_name][key] = total_scenarios
                else:
                    if key == 'score':
                        weighted_sum = 0.0
                        weighted_den = 0.0
                        any_valid = False
                        for stype, value, num_scenario in zip(scenario_types, values, scenario_numbers):
                            if value is None or (isinstance(value, float) and math.isnan(value)):
                                continue
                            w = float(self.scenario_type_weights.get(stype, 1))
                            n_eff = (
                                valid_counts.get((stype, key), num_scenario)
                                if valid_counts is not None
                                else num_scenario
                            )
                            weighted_sum += float(value) * float(n_eff) * w
                            weighted_den += float(n_eff) * w
                            any_valid = True
                        total_values = (weighted_sum / weighted_den) if (any_valid and weighted_den > 0.0) else None
                    else:
                        val_sum = 0.0
                        den_cnt = 0
                        any_valid = False
                        for stype, value, num_scenario in zip(scenario_types, values, scenario_numbers):
                            if value is None or (isinstance(value, float) and math.isnan(value)):
                                continue
                            val_sum += float(value)
                            n_eff = (
                                valid_counts.get((stype, key), num_scenario)
                                if valid_counts is not None
                                else num_scenario
                            )
                            den_cnt += int(n_eff)
                            any_valid = True
                        total_values = (val_sum / float(den_cnt)) if (any_valid and den_cnt > 0) else None

                    final_score_metric_columns[final_score_column_name][key] = total_values
        return final_score_metric_columns

    def _group_scenario_metrics(
        self, metric_dataframes: Dict[str, MetricStatisticsDataFrame], planner_name: str
    ) -> metric_aggregator_dict_column:
        """Fast block-direct scenario metric grouping (zero per-column pandas Series construction)."""
        if not is_fast_enabled():
            return super()._group_scenario_metrics(metric_dataframes=metric_dataframes, planner_name=planner_name)

        metric_names = sorted(metric_dataframes.keys())
        columns_template = {
            column: None
            for column in ['log_name', 'planner_name', 'aggregator_type', 'scenario_type', 'num_scenarios']
            + metric_names
            + ['score']
        }
        scenario_metric_columns: metric_aggregator_dict_column = {}
        agg_type = self._aggregator_type
        template_copy = columns_template.copy

        for metric_name, metric_dataframe in metric_dataframes.items():
            dataframe = metric_dataframe.query_scenarios(planner_names=(planner_name,))
            n_rows = len(dataframe)
            if n_rows == 0:
                continue
            cols_idx = dataframe.columns
            mgr = dataframe._mgr
            get_vals = mgr.iget_values
            scores = _col_to_list(get_vals(cols_idx.get_loc('metric_score')))
            has_scen_name = 'scenario_name' in cols_idx
            if has_scen_name:
                scen_names = _col_to_list(get_vals(cols_idx.get_loc('scenario_name')))
            else:
                scen_names = [None] * n_rows
            scen_types: Optional[List[Any]] = None
            log_names: Optional[List[Any]] = None
            planner_col: Optional[List[Any]] = None
            if not scenario_metric_columns or not has_scen_name:
                scen_types = _col_to_list(get_vals(cols_idx.get_loc('scenario_type')))
                log_names = _col_to_list(get_vals(cols_idx.get_loc('log_name')))
                planner_col = _col_to_list(get_vals(cols_idx.get_loc('planner_name')))
                for scenario_name, scenario_type, log_name, p_name, score in zip(
                    scen_names, scen_types, log_names, planner_col, scores
                ):
                    row_dict = scenario_metric_columns.get(scenario_name)
                    if row_dict is None:
                        row_dict = template_copy()
                        scenario_metric_columns[scenario_name] = row_dict
                    row_dict['log_name'] = log_name
                    row_dict['planner_name'] = p_name
                    row_dict['scenario_type'] = scenario_type
                    row_dict['aggregator_type'] = agg_type
                    row_dict[metric_name] = score
            else:
                for row_i, (scenario_name, score) in enumerate(zip(scen_names, scores)):
                    row_dict = scenario_metric_columns.get(scenario_name)
                    if row_dict is None:
                        if scen_types is None:
                            scen_types = _col_to_list(get_vals(cols_idx.get_loc('scenario_type')))
                            log_names = _col_to_list(get_vals(cols_idx.get_loc('log_name')))
                            planner_col = _col_to_list(get_vals(cols_idx.get_loc('planner_name')))
                        row_dict = template_copy()
                        row_dict['log_name'] = log_names[row_i]  # type: ignore[index]
                        row_dict['planner_name'] = planner_col[row_i]  # type: ignore[index]
                        row_dict['scenario_type'] = scen_types[row_i]
                        row_dict['aggregator_type'] = agg_type
                        scenario_metric_columns[scenario_name] = row_dict
                    row_dict[metric_name] = score
        return scenario_metric_columns

    def _compute_scenario_score(self, scenario_metric_columns: metric_aggregator_dict_column) -> None:
        """
        Compute scenario scores.
        :param scenario_metric_columns: Scenario metric column in the format of {scenario_names: {metric_column:
        value}}.
        """
        excluded_columns = _EXCLUDED_SCENARIO_COLUMNS
        mult_sets = {k: frozenset(v) if v else None for k, v in self._multiple_metrics.items()}
        default_mult = mult_sets["default"]
        weight_cache: Dict[str, Any] = {}
        get_weight = self._get_metric_weight
        for scenario_name, columns in scenario_metric_columns.items():
            metric_scores = 0.0
            sum_weights = 0.0
            multiple_factor = 1.0
            scenario_multiple_metrics = mult_sets.get(columns["scenario_type"], default_mult)
            for column_key, column_value in columns.items():
                # Skip if column key is excluded or the value is None
                if column_key in excluded_columns or column_value is None:
                    continue
                if scenario_multiple_metrics is not None and column_key in scenario_multiple_metrics:
                    multiple_factor *= column_value
                else:
                    weight = weight_cache.get(column_key)
                    if weight is None and column_key not in weight_cache:
                        weight = get_weight(metric_name=column_key)
                        weight_cache[column_key] = weight
                    assert column_value is not None, f"Metric: {column_key} value should not be None!"
                    assert weight is not None, f"Metric: {column_key} weight " f"should not be None!"
                    sum_weights += weight
                    metric_scores += weight * column_value
            weighted_average_score = metric_scores / sum_weights if sum_weights else 0.0
            final_score = multiple_factor * weighted_average_score
            columns['score'] = final_score

    def __call__(self, metric_dataframes: Dict[str, MetricStatisticsDataFrame]) -> None:
        """
        Run an aggregator to generate an aggregated parquet file.
        :param metric_dataframes: A dictionary of metric name and dataframe.
        """
        # Get all planner names
        planner_names = sorted(
            list(
                {
                    planner_name
                    for metric_statistic_dataframe in metric_dataframes.values()
                    for planner_name in metric_statistic_dataframe.planner_names
                }
            )
        )

        weighted_average_dataframe_columns: Dict[str, List[Any]] = dict()
        for planner_name in planner_names:

            metric_names = sorted(list(metric_dataframes.keys())) + ['score']
            dataframe_columns: Dict[str, List[Any]] = {
                'scenario': [],
                'log_name': [],
                'scenario_type': [],
                'num_scenarios': [],
                'planner_name': [],
                'aggregator_type': [],
            }
            not_metric_keys_list = list(dataframe_columns.keys())
            metric_name_columns: Dict[str, List[float]] = {metric_name: [] for metric_name in metric_names}
            dataframe_columns.update(metric_name_columns)
            # Group scenario metrics
            scenario_metric_columns = self._group_scenario_metrics(
                metric_dataframes=metric_dataframes, planner_name=planner_name
            )

            # Compute scenario scores
            self._compute_scenario_score(scenario_metric_columns=scenario_metric_columns)
            # Get metric columns based on scenario types
            scenario_type_metric_columns = self._group_scenario_type_metric(
                scenario_metric_columns=scenario_metric_columns
            )

            # Compute a final score based on scenario types
            scenario_type_final_metric_columns = self._group_final_score_metric(
                scenario_type_metric_columns=scenario_type_metric_columns
            )

            # Append scenario type metric columns to scenario metric columns
            scenario_metric_columns.update(scenario_type_metric_columns)

            # Append final_score metric columns to scenario metric columns
            scenario_metric_columns.update(scenario_type_final_metric_columns)

            # Arrange columns into dict format
            for scenario_name, columns in scenario_metric_columns.items():
                dataframe_columns['scenario'].append(scenario_name)
                for key, value in columns.items():
                    dataframe_columns[key].append(value)
            if not weighted_average_dataframe_columns:
                weighted_average_dataframe_columns.update(dataframe_columns)
            else:
                for column_name, value in weighted_average_dataframe_columns.items():
                    value += dataframe_columns[column_name]
        # Replace values that are None in the metric lists, otherwise nuboard crashes when visualizing
        for key, value in weighted_average_dataframe_columns.items():
            if None in value and any(x is not None for x in value) and key not in not_metric_keys_list:
                weighted_average_dataframe_columns[key] = [x if x is not None else 0.5 for x in value]

        # Save to a parquet file (defer pandas.DataFrame construction lazily in fast mode)
        if (
            is_fast_enabled()
            and _pa is not None
            and _pq is not None
            and not is_s3_path(self._parquet_file)
            and weighted_average_dataframe_columns
        ):
            try:
                _pq.write_table(_pa.Table.from_pydict(weighted_average_dataframe_columns), self._parquet_file)
                self._aggregated_metric_dataframe = None
                self._pending_agg_columns = weighted_average_dataframe_columns
                return
            except Exception:
                pass
        self._pending_agg_columns = None
        self._aggregated_metric_dataframe = pandas.DataFrame(data=weighted_average_dataframe_columns)
        self._save_parquet(dataframe=self._aggregated_metric_dataframe, save_path=self._parquet_file)
