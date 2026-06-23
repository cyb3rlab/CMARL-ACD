"""Editable install for the vendored NASim simulation package.

This packages the in-repo ``nasim/`` directory (the extended Network Attack
Simulator used by CMARL-ACD) so that ``import nasim`` works after:

    pip install -e .

It supersedes the previous requirements.txt pin to a remote fork commit, so the
code that runs is exactly the code in this repository.
"""
from setuptools import setup, find_packages

setup(
    name="nasim",
    version="0.12.0",
    description="Extended Network Attack Simulator for CMARL-ACD (competitive MARL cyber defense)",
    packages=find_packages(include=["nasim", "nasim.*"]),
    # Ship the benchmark scenario YAMLs bundled inside the package.
    package_data={"nasim": ["scenarios/benchmark/*.yaml"]},
    include_package_data=True,
    python_requires=">=3.9,<3.13",
)
