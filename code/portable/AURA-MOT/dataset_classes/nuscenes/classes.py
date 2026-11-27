from typing import List
from enum import Enum

class NuScenesClasses(Enum):
    car = 1
    pedestrian = 2
    bicycle = 3
    bus = 4
    motorcycle = 5
    trailer = 6
    truck = 7

ALL_NUSCENES_CLASS_NAMES: List[str] = [m.name for m in NuScenesClasses]
ALL_NUSCENES_CLASS_IDS: List[int] = [m.value for m in NuScenesClasses]

def name_from_id(class_id: int) -> str:
    return NuScenesClasses(class_id).name

def id_from_name(name: str) -> int:
    return NuScenesClasses[name].value
