"""Panda3D-based visualization for the micro real-estate environment."""
from __future__ import annotations

import os
from typing import Dict, Iterable, Optional

import numpy as np

try:  # pragma: no cover - Panda3D not available in CI
    from direct.showbase.ShowBase import ShowBase
    from panda3d.core import AmbientLight, DirectionalLight, LColor, LPoint3, NodePath
except Exception:  # pragma: no cover
    ShowBase = object  # type: ignore


class ParcelViewer:  # pragma: no cover - visualization only
    """Minimal Panda3D scene that displays parcels as colored boxes."""

    def __init__(self, max_parcels: int, headless: bool | None = None) -> None:
        self.max_parcels = max_parcels
        # Panda3D needs DISPLAY; allow offscreen for headless servers
        if headless is None:
            headless = os.environ.get("DISPLAY") in (None, "")
        self.app = ShowBase(windowType="offscreen" if headless else None)
        self.scene = self.app.render
        self._init_lights()
        self.parcel_nodes: Dict[int, NodePath] = {}
        self._build_grid()

    def _init_lights(self) -> None:
        ambient = AmbientLight("ambient")
        ambient.setColor(LColor(0.4, 0.4, 0.4, 1))
        ambient_np = self.scene.attachNewNode(ambient)
        self.scene.setLight(ambient_np)
        sun = DirectionalLight("sun")
        sun.setColor(LColor(0.9, 0.9, 0.8, 1))
        sun_np = self.scene.attachNewNode(sun)
        sun_np.setHpr(45, -45, 0)
        self.scene.setLight(sun_np)

    def _build_grid(self) -> None:
        spacing = 1.5
        for idx in range(self.max_parcels):
            cube = self.app.loader.loadModel("models/box")
            cube.reparentTo(self.scene)
            cube.setScale(0.4, 0.4, 0.1)
            cube.setPos(LPoint3((idx % 5) * spacing, (idx // 5) * spacing, 0))
            self.parcel_nodes[idx] = cube
        self.app.disableMouse()
        self.app.camera.setPos(3.5, -8, 6)
        self.app.camera.lookAt(LPoint3(3.5, 3.5, 0))

    def render(self, parcels: Iterable, metrics: Dict[str, float], return_pixels: bool = False):
        for parcel in parcels:
            node = self.parcel_nodes.get(parcel.parcel_id)
            if node is None:
                continue
            color = self._color_from_prob(parcel.sale_probability)
            if parcel.sold:
                color = (0.1, 0.8, 0.1, 1)
            elif not parcel.listed:
                color = (0.3, 0.3, 0.3, 1)
            node.setColor(color)
        self.app.taskMgr.step()
        if return_pixels:
            tex = self.app.dr.getScreenshot()
            return np.frombuffer(tex.getRamImage(), dtype=np.uint8).reshape((tex.getYSize(), tex.getXSize(), 4))[:, :, :3]
        return None

    def _color_from_prob(self, prob: float):
        prob = float(np.clip(prob, 0.0, 1.0))
        return (1 - prob, prob, 0.2, 1)

    def close(self) -> None:
        self.app.userExit()
