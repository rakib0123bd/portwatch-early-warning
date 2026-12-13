# Examples

| File | Produced by | Data |
|---|---|---|
| `port_risk.json` | `python -m portwatch export --data public --out examples/port_risk.json` | Public BTS snapshot; forecast month 2023-09 (retrospective, not current) |
| `port_risk_synthetic.json` | `python -m portwatch.export --data synthetic --out examples/port_risk_synthetic.json` | Synthetic generator; demonstration only |

Both follow the `portwatch.port_risk/v1` schema documented in
`docs/implementation_guide.md` and are checked by `tests/test_export_and_cli.py`.
