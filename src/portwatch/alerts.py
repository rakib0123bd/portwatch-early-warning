"""Early-warning alerts derived from port risk scores."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class PortAlert:
    port_code: str
    port_name: str
    period: str          # target month, YYYY-MM
    risk_score: float
    risk_level: str
    drivers: tuple[str, ...]

    @property
    def message(self) -> str:
        return (
            f"[{self.risk_level.upper()}] {self.port_name} ({self.port_code}) {self.period}: "
            f"risk score {self.risk_score:.2f} of elevated throughput pressure. "
            f"Drivers: {'; '.join(self.drivers)}."
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "drivers": list(self.drivers), "message": self.message}


def build_alerts(scores: pd.DataFrame) -> list[PortAlert]:
    """Alerts for every scored port whose ``alert`` flag is set, highest risk first."""
    flagged = scores[scores["alert"]].sort_values("risk_score", ascending=False)
    return [
        PortAlert(
            port_code=r.port_code,
            port_name=r.port_name,
            period=pd.Timestamp(r.period).strftime("%Y-%m"),
            risk_score=float(r.risk_score),
            risk_level=r.risk_level,
            drivers=tuple(r.drivers),
        )
        for r in flagged.itertuples(index=False)
    ]


def format_alerts(scores: pd.DataFrame, data_label: str) -> str:
    """Plain-text alert bulletin for the CLI."""
    alerts = build_alerts(scores)
    period = pd.Timestamp(scores["period"].iloc[0]).strftime("%Y-%m")
    as_of = pd.Timestamp(scores["as_of"].iloc[0]).strftime("%Y-%m")
    lines = [
        f"PortWatch early-warning bulletin - target month {period} (data through {as_of})",
        f"Data: {data_label.upper()}"
        + (" - demonstration only, not real ports' conditions" if data_label == "synthetic" else ""),
        f"{len(alerts)} alert(s) across {len(scores)} ports",
        "",
    ]
    lines += [a.message for a in alerts] or ["No port is at high or critical risk."]
    return "\n".join(lines)
