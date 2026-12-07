"""Sumbu grid evaluasi (Fase 2 Isaac Lab & Fase 3 MuJoCo). Python murni, tanpa isaaclab/torch."""

FRICTIONS = [0.1, 0.2, 0.35, 0.5, 0.8, 1.1, 1.5]
MASSES = [0.6, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5]
MOTORS = [0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2]
LATENCIES = [0, 1, 2, 3, 4, 6, 8, 10]  # step fisika (5 ms)
PUSHES = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]  # m/s
NOMINAL = dict(friction=0.8, mass=1.0, motor=1.0, latency=0, push=0.0)
PUSH_TIME_S = 5.0


def build_cells():
    cells = []
    for f in FRICTIONS:
        for m in MASSES:
            cells.append(dict(NOMINAL, group="heatmap", friction=f, mass=m))
    cells += [dict(NOMINAL, group="motor", motor=v) for v in MOTORS]
    cells += [dict(NOMINAL, group="latency", latency=v) for v in LATENCIES]
    cells += [dict(NOMINAL, group="push", push=v) for v in PUSHES]
    return cells
