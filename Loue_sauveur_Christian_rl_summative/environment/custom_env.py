"""Custom Gymnasium environment for the Micro-Real-Estate Parcel Optimiser."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from gymnasium import Env, spaces

try:  # Panda3D is only needed for visualization
    from .rendering import ParcelViewer
except Exception:  # pragma: no cover - Panda3D not installed in CI
    ParcelViewer = None  # type: ignore


@dataclass
class Parcel:
    """Simple data container representing a parcel."""

    parcel_id: int
    size: float
    zoning: int
    price: float
    time_on_market: int
    adjacency: List[int]
    sale_probability: float
    advertised: float
    listed: bool = True
    sold: bool = False
    history: List[Dict[str, float]] = field(default_factory=list)

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                self.size,
                float(self.zoning),
                self.price / 200_000,
                self.time_on_market / 100,
                self.sale_probability,
                self.advertised,
                float(self.listed),
                float(self.sold),
            ],
            dtype=np.float32,
        )


class MicroParcelEnv(Env):
    """Gymnasium environment modelling micro real-estate decisions."""

    metadata = {"render_modes": ["human", "rgb_array", "none"], "render_fps": 6}

    def __init__(
        self,
        max_parcels: int = 10,
        max_timesteps: int = 120,
        seed: Optional[int] = None,
        render_mode: str = "none",
        illegal_penalty: float = 10.0,
        time_penalty: float = 0.05,
        hold_penalty: float = 0.02,
        ad_cost_factor: float = 500.0,
        revenue_alpha: float = 0.035,
        bankruptcy_threshold: float = -50_000.0,
    ) -> None:
        super().__init__()
        self.max_parcels = max_parcels
        self.max_timesteps = max_timesteps
        self.render_mode = render_mode
        self.illegal_penalty = illegal_penalty
        self.time_penalty = time_penalty
        self.hold_penalty = hold_penalty
        self.ad_cost_factor = ad_cost_factor
        self.revenue_alpha = revenue_alpha
        self.bankruptcy_threshold = bankruptcy_threshold

        self.rng = np.random.default_rng(seed)
        self.viewer: Optional[ParcelViewer] = None

        # Action: [parcel_idx, decision, parameter]
        # decision 0: hold, 1: split, 2: merge, 3: adjust price, 4: advertise, 5: adjust global ad budget
        self.action_space = spaces.MultiDiscrete([max_parcels + 1, 6, 5])

        parcel_dim = 8
        self.observation_space = spaces.Dict(
            {
                "global": spaces.Box(low=0.0, high=1.0, shape=(6,), dtype=np.float32),
                "parcels": spaces.Box(low=-1.0, high=1.0, shape=(max_parcels, parcel_dim), dtype=np.float32),
                "resources": spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
            }
        )
        self._parcels: List[Parcel] = []
        self._adjacency: Dict[int, List[int]] = {}
        self._setup_rendering()

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def seed(self, seed: Optional[int] = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None):  # type: ignore[override]
        if seed is not None:
            self.seed(seed)
        self.timestep = 0
        self.cash = 250_000.0
        self.revenue = 0.0
        self.market_trend = self.rng.uniform(0.45, 0.65)
        self.interest_index = self.rng.uniform(0.4, 0.7)
        self.ad_budget = 60_000.0
        self.remaining_listings = self.max_parcels

        self._build_parcels()
        obs = self._get_obs()
        info = self._get_info()
        if self.render_mode == "human":
            self._render_env()
        return obs, info

    def step(self, action: np.ndarray):  # type: ignore[override]
        parcel_idx, decision, param = map(int, action)
        reward = 0.0
        illegal = False
        parcel = None
        if parcel_idx < len(self._parcels):
            parcel = self._parcels[parcel_idx]
        elif parcel_idx != self.max_parcels:
            illegal = True

        if not illegal:
            reward += self._apply_decision(parcel, decision, param)
        else:
            reward -= self.illegal_penalty

        self._market_drift()
        reward += self._simulate_sales()
        reward -= self.time_penalty
        reward -= self.hold_penalty * self._average_time_on_market()

        self.timestep += 1
        terminated = self.cash < self.bankruptcy_threshold or self._all_sold()
        truncated = self.timestep >= self.max_timesteps

        obs = self._get_obs()
        info = self._get_info()
        frame = None
        if self.render_mode in {"human", "rgb_array"}:
            frame = self._render_env(return_pixels=self.render_mode == "rgb_array")
        return obs, reward, terminated, truncated, {"frame": frame, **info}

    def render(self):  # pragma: no cover - visualization only
        return self._render_env(return_pixels=True)

    def close(self):  # pragma: no cover - visualization only
        if self.viewer:
            self.viewer.close()
            self.viewer = None

    # ------------------------------------------------------------------
    # Mechanics
    # ------------------------------------------------------------------
    def _build_parcels(self) -> None:
        self._parcels = []
        self._adjacency = {}
        grid_indices = np.arange(self.max_parcels)
        for pid in range(self.max_parcels):
            size = self.rng.uniform(0.15, 0.8)
            price = self.rng.uniform(60_000, 180_000)
            sale = self.rng.uniform(0.15, 0.4)
            neighbors = [n for n in grid_indices if n != pid and abs(n - pid) <= 2]
            self._parcels.append(
                Parcel(
                    parcel_id=pid,
                    size=size,
                    zoning=int(self.rng.integers(0, 3)),
                    price=price,
                    time_on_market=0,
                    adjacency=neighbors,
                    sale_probability=sale,
                    advertised=0.0,
                )
            )
            self._adjacency[pid] = neighbors

    def _apply_decision(self, parcel: Optional[Parcel], decision: int, param: int) -> float:
        if decision == 0 or parcel is None:
            return 0.0 if parcel is not None else -self.illegal_penalty
        if not parcel.listed or parcel.sold:
            return -self.illegal_penalty

        if decision == 1:  # split
            if parcel.size <= 0.2:
                return -self.illegal_penalty
            parcel.size *= 0.6
            twin = Parcel(
                parcel_id=len(self._parcels),
                size=parcel.size * 0.9,
                zoning=parcel.zoning,
                price=parcel.price * 0.6,
                time_on_market=parcel.time_on_market,
                adjacency=list(parcel.adjacency),
                sale_probability=max(0.05, parcel.sale_probability - 0.05),
                advertised=parcel.advertised * 0.5,
            )
            self._parcels.append(twin)
            self._adjacency[twin.parcel_id] = list(twin.adjacency)
            return -1.0
        if decision == 2:  # merge
            neighbors = [self._parcels[n] for n in parcel.adjacency if self._valid_merge_target(n)]
            if not neighbors:
                return -self.illegal_penalty
            target = self.rng.choice(neighbors)
            parcel.size += target.size
            parcel.price += target.price
            parcel.sale_probability = min(0.95, parcel.sale_probability + 0.05)
            target.listed = False
            return 2.0
        if decision == 3:  # adjust price
            deltas = [-0.1, -0.05, 0.0, 0.05, 0.1]
            delta = deltas[param % len(deltas)]
            parcel.price = max(30_000, parcel.price * (1 + delta))
            return -abs(delta) * 0.5
        if decision == 4:  # advertise parcel
            intensities = [0.0, 0.25, 0.5, 0.75, 1.0]
            intensity = intensities[param % len(intensities)]
            parcel.advertised = intensity
            cost = intensity * self.ad_cost_factor
            self.cash -= cost
            return -cost * 0.0005
        if decision == 5:  # global ad budget tweak
            delta = (param - 2) * 5_000
            self.ad_budget = max(0.0, self.ad_budget + delta)
            return -abs(delta) * 0.0001
        return -self.illegal_penalty

    def _valid_merge_target(self, idx: int) -> bool:
        if idx >= len(self._parcels):
            return False
        target = self._parcels[idx]
        return target.listed and not target.sold

    def _market_drift(self) -> None:
        self.market_trend = float(np.clip(self.market_trend + self.rng.normal(0, 0.01), 0.0, 1.0))
        self.interest_index = float(np.clip(self.interest_index + self.rng.normal(0, 0.01), 0.0, 1.0))
        for parcel in self._parcels:
            if parcel.listed and not parcel.sold:
                parcel.time_on_market += 1
                parcel.history.append({"price": parcel.price, "prob": parcel.sale_probability})

    def _simulate_sales(self) -> float:
        reward = 0.0
        for parcel in self._parcels:
            if parcel.sold or not parcel.listed:
                continue
            sale_prob = self._sale_probability(parcel)
            parcel.sale_probability = sale_prob
            if self.rng.random() < sale_prob:
                parcel.sold = True
                parcel.listed = False
                payout = parcel.price * self.revenue_alpha
                self.cash += payout
                self.revenue += payout
                reward += payout
        return reward

    def _sale_probability(self, parcel: Parcel) -> float:
        price_factor = np.clip(1.2 - parcel.price / 200_000, 0.05, 1.0)
        ad_factor = np.clip(0.2 + parcel.advertised * 0.7, 0.1, 1.0)
        time_factor = np.clip(1.0 - parcel.time_on_market / self.max_timesteps, 0.1, 1.0)
        market_factor = 0.6 * self.market_trend + 0.4 * self.interest_index
        return float(np.clip(price_factor * ad_factor * time_factor * market_factor, 0.01, 0.98))

    def _average_time_on_market(self) -> float:
        times = [p.time_on_market for p in self._parcels if p.listed and not p.sold]
        return float(np.mean(times)) if times else 0.0

    def _all_sold(self) -> bool:
        return all(p.sold or not p.listed for p in self._parcels)

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------
    def _get_obs(self) -> Dict[str, np.ndarray]:
        parcel_arrays = [parcel.as_array() for parcel in self._parcels[: self.max_parcels]]
        pad_size = self.max_parcels - len(parcel_arrays)
        if pad_size > 0:
            filler = np.zeros(8, dtype=np.float32)
            parcel_arrays.extend([filler.copy() for _ in range(pad_size)])
        parcels = np.stack(parcel_arrays, axis=0) if parcel_arrays else np.zeros((self.max_parcels, 8), dtype=np.float32)
        global_state = np.array(
            [
                self.timestep / self.max_timesteps,
                self.market_trend,
                self.interest_index,
                np.clip(self.ad_budget / 100_000, 0.0, 1.0),
                np.clip(self.revenue / 500_000, 0.0, 1.0),
                sum(p.listed for p in self._parcels) / self.max_parcels,
            ],
            dtype=np.float32,
        )
        resources = np.array(
            [
                np.clip(self.cash / 400_000, -1.0, 1.0),
                np.clip(self.remaining_listings / self.max_parcels, 0.0, 1.0),
                np.clip(self.ad_budget / 120_000, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        return {"global": global_state, "parcels": parcels, "resources": resources}

    def _get_info(self) -> Dict[str, float]:
        return {
            "cash": float(self.cash),
            "revenue": float(self.revenue),
            "market_trend": float(self.market_trend),
        }

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _setup_rendering(self) -> None:  # pragma: no cover - viz only
        if self.render_mode == "human" and ParcelViewer:
            self.viewer = ParcelViewer(self.max_parcels)

    def _render_env(self, return_pixels: bool = False):  # pragma: no cover - viz only
        if not self.viewer:
            if self.render_mode == "human" and ParcelViewer:
                self.viewer = ParcelViewer(self.max_parcels)
            elif return_pixels:
                return np.zeros((240, 320, 3), dtype=np.uint8)
            else:
                return None
        return self.viewer.render(self._parcels, self._get_info(), return_pixels=return_pixels)
