import sys
import os
import numpy as np
import math

sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "..", "..", "OpenGL_Modelling")
)

from core.scene_graph import Node
from core.molecule import MoleculeFactory, CPK_COLORS
from libs.transform import rotate


BOHR_ELEMENTS = {
    "H": 1,
    "He": 2,
    "Li": 3,
    "Be": 4,
    "B": 5,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Ne": 10
}


class BohrAtom(Node):
    def __init__(self, element="H"):
        super().__init__(name=f"Bohr_{element}")

        self.shell_speeds = [90.0, 45.0, 25.0, 15.0]

        # Use appropriate color for nucleus if defined, otherwise default orange
        nuc_color = CPK_COLORS.get(element, CPK_COLORS.get("Nucleus", (1.0, 0.3, 0.0)))
        
        self.nucleus = MoleculeFactory.create_atom(element, [0.0, 0.0, 0.0])
        self.nucleus.set_color(nuc_color)
        self.nucleus.set_shininess(32.0)
        self.add_child(self.nucleus)

        self.shells = []
        self.electrons = []
        self.orbits = []

        z = BOHR_ELEMENTS.get(element, 1)
        remaining = z
        shell_capacities = [2, 8, 18, 32]

        for n, capacity in enumerate(shell_capacities):
            if remaining <= 0:
                break
            
            num_e = min(remaining, capacity)
            remaining -= num_e
            
            radius = (n + 1) * 1.5
            
            shell = Node(name=f"Shell_{n + 1}", position=[0.0, 0.0, 0.0])
            shell.set_rotation(0, 0, 0)
            self.add_child(shell)
            self.shells.append(shell)

            from core.molecule import OrbitPath

            orbit = OrbitPath(radius=radius, segments=64)
            orbit.set_color((0.3, 0.3, 0.3))
            self.add_child(orbit)
            self.orbits.append(orbit)

            for i in range(num_e):
                angle = 2 * math.pi * i / num_e
                ex = radius * math.cos(angle)
                ez = radius * math.sin(angle)

                electron = MoleculeFactory.create_atom("Electron", [ex, 0.0, ez])
                electron.set_color(CPK_COLORS.get("Electron", (0.0, 0.8, 1.0)))
                electron.set_shininess(64.0)
                shell.add_child(electron)
                self.electrons.append(electron)

    def update(self, time, delta_time):
        for i, shell in enumerate(self.shells):
            omega = self.shell_speeds[i % len(self.shell_speeds)]
            angle = omega * time
            shell.set_rotation(0, angle, 0)

    def set_visible(self, visible):
        for orbit in self.orbits:
            orbit.geometry = None if not visible else self.orbits[0].geometry

    def dispose(self):
        pass
