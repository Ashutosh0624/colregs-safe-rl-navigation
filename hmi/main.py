"""
Qt-QML HMI — Python Backend

Bridge between RL/Z3 system and QML dashboard.
Exposes ship state, COLREGS situation, and Z3 stats
to QML frontend via Qt properties and signals.

Architecture:
    ShipBridge (QObject) ← ship state + Z3 stats
         ↓ Qt signals
    QML Dashboard ← renders in real-time

Author: Ashutosh Kumar Tiwari
Date:   26th July 2026
"""

import sys
import os
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PyQt6.QtCore import (
    QObject, QTimer, pyqtSignal, pyqtProperty, pyqtSlot, Qt
)
from PyQt6.QtWidgets import QApplication
from PyQt6.QtQml import QQmlApplicationEngine
from PyQt6.QtGui import QGuiApplication

from environment.ship_env_colregs import COLREGSEnv
from stable_baselines3 import PPO


class ShipBridge(QObject):
    """
    Qt bridge between Python RL system and QML dashboard.

    Exposes ship state as Qt properties with change signals.
    QML binds to these properties for real-time updates.
    """

    # ── Signals ───────────────────────────────────────────────
    shipXChanged         = pyqtSignal()
    shipYChanged         = pyqtSignal()
    shipHeadingChanged   = pyqtSignal()
    shipSpeedChanged     = pyqtSignal()
    rudderAngleChanged   = pyqtSignal()

    intruderXChanged     = pyqtSignal()
    intruderYChanged     = pyqtSignal()
    intruderHeadingChanged = pyqtSignal()

    goalXChanged         = pyqtSignal()
    goalYChanged         = pyqtSignal()

    dwpChanged           = pyqtSignal()
    dcChanged            = pyqtSignal()
    chiEChanged          = pyqtSignal()

    situationChanged     = pyqtSignal()
    z3OverridesChanged   = pyqtSignal()
    z3OverheadChanged    = pyqtSignal()
    episodeRewardChanged = pyqtSignal()
    stepCountChanged     = pyqtSignal()
    isRunningChanged     = pyqtSignal()
    successRateChanged   = pyqtSignal()

    def __init__(self):
        super().__init__()

        # Ship state
        self._ship_x       = 0.0
        self._ship_y       = 0.0
        self._ship_heading = 0.0
        self._ship_speed   = 1.0
        self._rudder_angle = 0.0

        # Intruder state
        self._intruder_x       = 0.0
        self._intruder_y       = 0.0
        self._intruder_heading = 0.0

        # Goal
        self._goal_x = 10.0
        self._goal_y = 10.0

        # Navigation
        self._dwp   = 0.0
        self._dc    = 0.0
        self._chi_e = 0.0

        # COLREGS + Z3
        self._situation   = 'SAFE'
        self._z3_overrides = 0
        self._z3_overhead  = 0.0

        # Episode
        self._episode_reward = 0.0
        self._step_count     = 0
        self._is_running     = False

        # Statistics
        self._total_episodes  = 0
        self._success_count   = 0
        self._success_rate    = 0.0

        # RL system
        self._env   = None
        self._model = None
        self._obs   = None

        # Timer — 100ms update (10 Hz)
        self._timer = QTimer()
        self._timer.timeout.connect(self._step)
        self._timer.setInterval(100)

    # ── Qt Properties ─────────────────────────────────────────

    @pyqtProperty(float, notify=shipXChanged)
    def shipX(self): return self._ship_x

    @pyqtProperty(float, notify=shipYChanged)
    def shipY(self): return self._ship_y

    @pyqtProperty(float, notify=shipHeadingChanged)
    def shipHeading(self): return float(np.degrees(self._ship_heading))

    @pyqtProperty(float, notify=shipSpeedChanged)
    def shipSpeed(self): return self._ship_speed * 24.0  # knots

    @pyqtProperty(float, notify=rudderAngleChanged)
    def rudderAngle(self): return self._rudder_angle

    @pyqtProperty(float, notify=intruderXChanged)
    def intruderX(self): return self._intruder_x

    @pyqtProperty(float, notify=intruderYChanged)
    def intruderY(self): return self._intruder_y

    @pyqtProperty(float, notify=intruderHeadingChanged)
    def intruderHeading(self): return float(np.degrees(self._intruder_heading))

    @pyqtProperty(float, notify=goalXChanged)
    def goalX(self): return self._goal_x

    @pyqtProperty(float, notify=goalYChanged)
    def goalY(self): return self._goal_y

    @pyqtProperty(float, notify=dwpChanged)
    def dwp(self): return self._dwp

    @pyqtProperty(float, notify=dcChanged)
    def dc(self): return self._dc

    @pyqtProperty(float, notify=chiEChanged)
    def chiE(self): return self._chi_e

    @pyqtProperty(str, notify=situationChanged)
    def situation(self): return self._situation

    @pyqtProperty(int, notify=z3OverridesChanged)
    def z3Overrides(self): return self._z3_overrides

    @pyqtProperty(float, notify=z3OverheadChanged)
    def z3Overhead(self): return self._z3_overhead

    @pyqtProperty(float, notify=episodeRewardChanged)
    def episodeReward(self): return self._episode_reward

    @pyqtProperty(int, notify=stepCountChanged)
    def stepCount(self): return self._step_count

    @pyqtProperty(bool, notify=isRunningChanged)
    def isRunning(self): return self._is_running

    @pyqtProperty(float, notify=successRateChanged)
    def successRate(self): return self._success_rate

    # ── Slots (called from QML) ───────────────────────────────

    @pyqtSlot()
    def start(self):
        """Start simulation — called from QML Start button."""
        if self._env is None:
            self._init_env()
        self._is_running = True
        self.isRunningChanged.emit()
        self._timer.start()
        print("Simulation started")

    @pyqtSlot()
    def stop(self):
        """Stop simulation — called from QML Stop button."""
        self._is_running = False
        self.isRunningChanged.emit()
        self._timer.stop()
        print("Simulation stopped")

    @pyqtSlot()
    def reset(self):
        """Reset episode — called from QML Reset button."""
        self._timer.stop()
        self._init_env()
        self._is_running = False
        self.isRunningChanged.emit()
        print("Simulation reset")

    @pyqtSlot(str)
    def setEncounterType(self, encounter_type: str):
        """Set COLREGS encounter type from QML."""
        if self._env is not None:
            self._env.encounter_type = encounter_type
            self.reset()

    # ── Internal Methods ──────────────────────────────────────

    def _init_env(self):
        """Initialize RL environment and load model."""
        print("Initializing environment...")
        self._env = COLREGSEnv(
            encounter_type   = 'random',
            intruder_enabled = True
        )

        # Load trained model
        model_path = 'results/models/colregs_ppo_stage2_final.zip'
        if os.path.exists(model_path):
            self._model = PPO.load(model_path)
            print(f"Model loaded: {model_path}")
        else:
            # Fallback to Phase 1 model
            model_path = 'results/models/ship_ppo_v3_final.zip'
            if os.path.exists(model_path):
                self._model = PPO.load(model_path)
                print(f"Fallback model loaded: {model_path}")

        # Reset environment
        self._obs, _ = self._env.reset(seed=42)
        self._episode_reward = 0.0
        self._step_count     = 0

        # Update initial display
        self._update_display({
            'dwp'                : 0.0,
            'dc'                 : 0.0,
            'chi_e'              : 0.0,
            'colregs_situation'  : 'SAFE',
            'z3_overrides'       : 0,
            'z3_overhead_ms'     : 0.0,
            'n_steps'            : 0,
        })

    def _step(self):
        """Execute one simulation step — called by timer."""
        if self._env is None or self._model is None:
            return

        try:
            # Get PPO action
            action, _ = self._model.predict(
                self._obs, deterministic=True
            )

            # Step environment (Z3 verify inside)
            self._obs, reward, terminated, truncated, info = \
                self._env.step(action)

            self._episode_reward += reward
            self._step_count     += 1

            # Update display
            self._update_display(info)

            # Episode end
            if terminated or truncated:
                self._total_episodes += 1
                if info['dwp'] < 0.5:
                    self._success_count += 1
                self._success_rate = (
                    100.0 * self._success_count / self._total_episodes
                )
                self.successRateChanged.emit()

                # Auto-reset
                self._obs, _ = self._env.reset()
                self._episode_reward = 0.0
                self._step_count     = 0

        except Exception as e:
            print(f"Step error: {e}")
            self._timer.stop()

    def _update_display(self, info: dict):
        """Update all Qt properties from environment info."""
        state = self._env.get_ship_state()
        goal  = self._env.get_goal()
        intruder = self._env.get_intruder_state()

        # Ship state
        self._ship_x       = state.x
        self._ship_y       = state.y
        self._ship_heading = state.psi
        self._ship_speed   = state.u
        self._rudder_angle = state.delta

        self.shipXChanged.emit()
        self.shipYChanged.emit()
        self.shipHeadingChanged.emit()
        self.shipSpeedChanged.emit()
        self.rudderAngleChanged.emit()

        # Goal
        if goal:
            self._goal_x = goal[0]
            self._goal_y = goal[1]
            self.goalXChanged.emit()
            self.goalYChanged.emit()

        # Intruder
        if intruder:
            self._intruder_x       = intruder['x']
            self._intruder_y       = intruder['y']
            self._intruder_heading = intruder['psi']
            self.intruderXChanged.emit()
            self.intruderYChanged.emit()
            self.intruderHeadingChanged.emit()

        # Navigation
        self._dwp   = info.get('dwp', 0.0)
        self._dc    = info.get('dc', 0.0)
        self._chi_e = info.get('chi_e', 0.0)
        self.dwpChanged.emit()
        self.dcChanged.emit()
        self.chiEChanged.emit()

        # COLREGS + Z3
        self._situation    = info.get('colregs_situation', 'SAFE')
        self._z3_overrides = info.get('z3_overrides', 0)
        self._z3_overhead  = info.get('z3_overhead_ms', 0.0)
        self.situationChanged.emit()
        self.z3OverridesChanged.emit()
        self.z3OverheadChanged.emit()

        # Episode
        self.episodeRewardChanged.emit()
        self._step_count = info.get('n_steps', self._step_count)
        self.stepCountChanged.emit()


def main():
    """Launch Qt-QML HMI."""
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    app = QGuiApplication(sys.argv)
    app.setApplicationName("COLREGS Ship Navigation HMI")
    app.setOrganizationName("Safran Electronics & Defense")

    # Create bridge
    bridge = ShipBridge()

    # QML engine
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty("bridge", bridge)

    # Load QML
    qml_path = os.path.join(os.path.dirname(__file__), 'main.qml')
    engine.load(qml_path)

    if not engine.rootObjects():
        print("Error: Could not load QML file")
        sys.exit(1)

    print("COLREGS Ship Navigation HMI started")
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
