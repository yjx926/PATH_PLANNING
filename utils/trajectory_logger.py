import csv
import json
import os
import time
from typing import Any, Dict, Iterable, List, Optional


class TrajectoryLogger:
    """
    轨迹记录器（骨架版）

    职责：
    - 管理输出目录结构（episode_n 子目录）
    - 写入环境快照 env_snapshot.json
    - 按步写入 trajectory.csv（固定列头）
    - 写入 meta.json 基本元信息

    使用方式：
    - logger = TrajectoryLogger(output_dir, episode_num)
    - logger.start_logging()
    - logger.log_environment(env_snapshot_dict)
    - logger.log_step(step_dict)
    - logger.finalize()
    """

    DEFAULT_CSV_HEADERS: List[str] = [
        "episode_step",
        "time",
        "uav_x",
        "uav_y",
        "uav_z",
        "uav_heading_deg",
        "uav_speed",
        "current_hover_x",
        "current_hover_y",
        "current_subgoal_x",
        "current_subgoal_y",
        "covered_nodes_count",
        "covered_node_ids",
        "path_mode",
        "event_flags",
        "reward",
    ]

    def __init__(self, output_root_dir: str, episode_num: int) -> None:
        self.output_root_dir: str = output_root_dir
        self.episode_num: int = episode_num

        self.run_dir: Optional[str] = None
        self._csv_file = None
        self._csv_writer: Optional[csv.DictWriter] = None
        self._csv_headers: List[str] = list(self.DEFAULT_CSV_HEADERS)
        self._started: bool = False
        self._start_ts: float = 0.0

    def start_logging(self) -> None:
        """初始化输出目录并准备文件句柄。多次调用将被忽略。"""
        if self._started:
            return

        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        episode_dir_name = f"episode_{self.episode_num}_{ts}"
        self.run_dir = os.path.join(self.output_root_dir, episode_dir_name)
        os.makedirs(self.run_dir, exist_ok=True)

        # 打开 CSV 文件并写入表头
        csv_path = os.path.join(self.run_dir, "trajectory.csv")
        self._csv_file = open(csv_path, mode="w", newline="", encoding="utf-8")
        self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=self._csv_headers)
        self._csv_writer.writeheader()

        # 写 meta.json（基础信息）
        meta_path = os.path.join(self.run_dir, "meta.json")
        meta = {
            "episode": self.episode_num,
            "created_at": ts,
            "version": 1,
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        self._started = True
        self._start_ts = time.time()

    def log_environment(self, env_snapshot: Dict[str, Any]) -> None:
        """
        写入环境快照文件 env_snapshot.json。

        参数 env_snapshot 需为可 JSON 序列化的字典结构。
        """
        if not self._started or not self.run_dir:
            return
        env_path = os.path.join(self.run_dir, "env_snapshot.json")
        try:
            with open(env_path, "w", encoding="utf-8") as f:
                json.dump(env_snapshot, f, ensure_ascii=False, indent=2)
        except Exception:
            # 快速失败但不影响主流程
            pass

    def log_step(self, step_record: Dict[str, Any]) -> None:
        """
        写入单步轨迹记录。

        要求 step_record 包含 DEFAULT_CSV_HEADERS 对应的键；缺失键将补为 N/A。
        多余键将被忽略。
        """
        if not self._started or self._csv_writer is None:
            return

        row: Dict[str, Any] = {}
        for key in self._csv_headers:
            value = step_record.get(key, "N/A")
            # 简单序列化列表/集合为分隔字符串
            if key == "covered_node_ids" and isinstance(value, (list, tuple, set)):
                try:
                    value = "|".join(str(x) for x in value)
                except Exception:
                    value = "N/A"
            row[key] = value

        try:
            self._csv_writer.writerow(row)
        except Exception:
            # 写入异常不应阻断仿真
            pass

    def finalize(self) -> None:
        """收尾操作：关闭文件句柄。可安全多次调用。"""
        try:
            if self._csv_file is not None:
                self._csv_file.flush()
                self._csv_file.close()
        except Exception:
            pass
        finally:
            self._csv_file = None
            self._csv_writer = None
            self._started = False


