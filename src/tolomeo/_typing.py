from typing import Literal

Projection = Literal["sin", "tan", "zea"]
Frame = Literal["radec", "azel"]
PlotCoords = Literal["offset", "world", "pixel"]
CommonModeMethod = Literal["median", "mean", "corr"]
ResidualNorm = Literal["plain", "preconditioned", "m_inverse"]
Solver = Literal["cg", "minres"]
# what to do with an output file that exists: see tolomeo.io.output_path
IfExists = Literal["error", "overwrite", "number", "timestamp"]
SolarSystemBody = Literal[
    "sun",
    "mercury",
    "venus",
    "moon",
    "mars",
    "jupiter",
    "saturn",
    "uranus",
    "neptune",
    "pluto",
]
EphemeridesType = Literal["builtin", "jpl", "de430", "de432s", "de440", "de440s"]
TemperatureType = Literal["antenna", "brightness", "cmb"]
