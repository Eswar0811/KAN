Scripts behind the atrial (3-D) and planar simulation figures. Python 3, numpy, scipy, matplotlib, pyvista, meshio.
Inputs: a clone of https://github.com/Eswar0811/KAN (KAN_REPO) and FiberNet data/LA_model.vtk (LA_VTK, not redistributed).

la_sim.py        P1 surface-FEM Aliev-Panfilov on the FiberNet atrium: true vs synthetic field, residual monitor
                 (independent discretisation), gauge sweep, virtual electrograms. ~25 s.
                 Gives the atrial rows of Table 1 (K_own 1.54/130/0.64, Q_drop 204, Q_gauge 244, EGM r 0.26 vs 0.998, AT r 0.958).
la_figures.py    3-D figures from la_sim.py output (Figs 5 and 6).
la_sim_maps.py   Activation and conduction-velocity maps (246 inactive scar nodes, 11/558 conducting triangles).
la_render.py     Figs 3 and 7 from la_sim_maps.py output.
gen_heart_figs.py  Planar substrate figure (Fig 2) and the least-residual sweep (Sec 3.5) from the repo's own solver.

Order:  python3 -I la_sim.py ; python3 -I la_figures.py ; python3 -I la_sim_maps.py ; python3 -I la_render.py ; python3 -I gen_heart_figs.py
