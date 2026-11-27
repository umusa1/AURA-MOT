"""Setuptools metadata and tracker-runtime dependencies for AURA-MOT.

The recorded detector-generation tools use separate Python/CUDA environments;
this setup targets tracking with the precomputed detector outputs in this release.
"""
from setuptools import find_packages, setup

SOURCE_ROOT = "code/portable/AURA-MOT"

setup(
    name="aura-mot",
    version="1.0.0",
    description="Uncertainty-aware camera-LiDAR multi-object tracking",
    packages=find_packages(where=SOURCE_ROOT),
    package_dir={"": SOURCE_ROOT},
    python_requires=">=3.7,<3.8",
    install_requires=[
        "filterpy==1.4.5",
        "imageio==2.19.3",
        "matplotlib==3.5.3",
        "motmetrics==1.1.3",
        "numba==0.46.0",
        "numpy==1.21.6",
        "nuscenes-devkit==1.1.0",
        "opencv-python==4.11.0.86",
        "optuna==4.0.0",
        "pandas==1.3.5",
        "Pillow==9.5.0",
        "pyquaternion==0.9.5",
        "scikit-learn==1.0.2",
        "scipy==1.7.3",
        "torch==1.13.1",
        "ujson==5.7.0",
    ],
)
