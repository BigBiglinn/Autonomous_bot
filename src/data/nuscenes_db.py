"""Minimal nuScenes reader: the JSON tables + the geometry we need. No devkit.

Why not nuscenes-devkit: it pulls in heavy deps, and all the cache builder
needs is table lookups and 4x4 transforms. The devkit is still used for the
official evaluation later.

Frames:
    global  - map frame
    ego     - car body frame at one timestamp (ego_pose)
    lidar   - LIDAR_TOP frame (calibrated_sensor of the lidar)
    cam     - camera frame (x right, y down, z forward)
Every transform here is a 4x4 matrix T_a_from_b: p_a = T_a_from_b @ p_b.
"""
import json
from pathlib import Path

import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT")

# nuscenes-devkit eval/detection/utils.py: category_to_detection_name
DETECTION_MAP = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}

TABLES = ("scene", "sample", "sample_data", "sample_annotation", "ego_pose",
          "calibrated_sensor", "sensor", "instance", "category", "attribute", "log")


# ---------------------------------------------------------------- geometry
def quat_to_rot(q):
    """nuScenes quaternion [w, x, y, z] -> 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def rot_to_quat(R):
    """3x3 rotation matrix -> quaternion [w, x, y, z] (w >= 0)."""
    t = np.trace(R)
    if t > 0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def make_transform(translation, rotation_quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_rot(rotation_quat)
    T[:3, 3] = translation
    return T


def invert(T):
    Ti = np.eye(4)
    R, t = T[:3, :3], T[:3, 3]
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


def transform_points(T, xyz):
    return xyz @ T[:3, :3].T + T[:3, 3]


def yaw_of(R):
    """Heading of a rotation matrix: angle of its x axis in the xy plane."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


# ---------------------------------------------------------------- tables
class NuScenesDB:
    """Loads v1.0-*/ JSON tables and indexes every record by token."""

    def __init__(self, root, version="v1.0-mini"):
        self.root = Path(root)
        self.version = version
        table_dir = self.root / version
        if not table_dir.is_dir():
            raise FileNotFoundError(f"{table_dir} not found (extract the {version} metadata there)")
        self.tables = {}
        for name in TABLES:
            with open(table_dir / f"{name}.json", encoding="utf-8") as f:
                self.tables[name] = json.load(f)
        self._index = {name: {r["token"]: r for r in rows} for name, rows in self.tables.items()}

        # convenience lookups
        for r in self.tables["calibrated_sensor"]:
            r["channel"] = self._index["sensor"][r["sensor_token"]]["channel"]
        self.sample_data_by_channel = {}            # (sample_token, channel) -> keyframe sample_data
        for sd in self.tables["sample_data"]:
            if sd["is_key_frame"]:
                ch = self._index["calibrated_sensor"][sd["calibrated_sensor_token"]]["channel"]
                self.sample_data_by_channel[(sd["sample_token"], ch)] = sd
        self.anns_by_sample = {}
        for a in self.tables["sample_annotation"]:
            self.anns_by_sample.setdefault(a["sample_token"], []).append(a)

    def get(self, table, token):
        return self._index[table][token]

    # ---- per sample_data transforms
    def sensor_to_ego(self, sd):
        cs = self.get("calibrated_sensor", sd["calibrated_sensor_token"])
        return make_transform(cs["translation"], cs["rotation"])

    def ego_to_global(self, sd):
        pose = self.get("ego_pose", sd["ego_pose_token"])
        return make_transform(pose["translation"], pose["rotation"])

    def sensor_to_global(self, sd):
        return self.ego_to_global(sd) @ self.sensor_to_ego(sd)

    def intrinsic(self, sd):
        return np.array(self.get("calibrated_sensor", sd["calibrated_sensor_token"])["camera_intrinsic"])

    # ---- annotations
    def category_name(self, ann):
        inst = self.get("instance", ann["instance_token"])
        return self.get("category", inst["category_token"])["name"]

    def attribute_name(self, ann):
        if not ann["attribute_tokens"]:
            return ""
        return self.get("attribute", ann["attribute_tokens"][0])["name"]

    def box_velocity(self, ann, max_time_diff=1.5):
        """Global-frame velocity (3,), same rule as nuscenes-devkit NuScenes.box_velocity.
        NaN when it can't be estimated."""
        has_prev, has_next = ann["prev"] != "", ann["next"] != ""
        if not has_prev and not has_next:
            return np.full(3, np.nan)
        first = self.get("sample_annotation", ann["prev"]) if has_prev else ann
        last = self.get("sample_annotation", ann["next"]) if has_next else ann
        dt = 1e-6 * (self.get("sample", last["sample_token"])["timestamp"] -
                     self.get("sample", first["sample_token"])["timestamp"])
        if has_prev and has_next:
            max_time_diff *= 2
        if dt > max_time_diff or dt <= 0:
            return np.full(3, np.nan)
        return (np.array(last["translation"]) - np.array(first["translation"])) / dt

    def scene_of(self, sample):
        return self.get("scene", sample["scene_token"])

    def location_of(self, scene):
        return self.get("log", scene["log_token"])["location"]
