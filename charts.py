import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_xray_figure(df: pd.DataFrame) -> go.Figure:
    """Builds the interactive GOES X-ray chart with a 6-hour background trend projection."""
    fig = go.Figure()

    if not df.empty:
        fig.add_trace(
            go.Scatter(
                x=df["time_tag"],
                y=df["flux"],
                mode="lines",
                name="Observed Flux",
                line=dict(color="#1f77b4", width=2),
                hovertemplate="<b>%{x|%H:%M UTC}</b><br>Flux: %{y:.2e} W/m²<extra></extra>",
            )
        )

        last_time = df["time_tag"].max()
        recent = df[df["time_tag"] >= last_time - pd.Timedelta(hours=3)].copy()
        if len(recent) >= 10:
            t_hours = (
                recent["time_tag"] - recent["time_tag"].min()
            ).dt.total_seconds() / 3600.0
            slope, intercept = np.polyfit(t_hours, np.log10(recent["flux"]), 1)
            slope = float(np.clip(slope, -0.15, 0.15))

            future_times = pd.date_range(
                last_time, last_time + pd.Timedelta(hours=6), periods=13
            )
            future_hours = (
                future_times - recent["time_tag"].min()
            ).total_seconds() / 3600.0
            projected_flux = 10 ** (intercept + slope * future_hours)

            fig.add_vrect(
                x0=last_time,
                x1=future_times[-1],
                fillcolor="rgba(148, 103, 189, 0.10)",
                line_width=0,
                annotation_text="6h Forecast Window",
                annotation_position="top left",
            )
            fig.add_trace(
                go.Scatter(
                    x=future_times,
                    y=projected_flux,
                    mode="lines",
                    name="6h Background Trend",
                    line=dict(color="#9467bd", width=2, dash="dot"),
                    hovertemplate="<b>%{x|%H:%M UTC}</b><br>Projected Baseline: %{y:.2e} W/m²<extra></extra>",
                )
            )

    fig.add_hline(
        y=1e-6, line_dash="dash", line_color="green", annotation_text="C-Class (Minor)"
    )
    fig.add_hline(
        y=1e-5,
        line_dash="dash",
        line_color="orange",
        annotation_text="M-Class (Moderate)",
    )
    fig.add_hline(
        y=1e-4, line_dash="dash", line_color="red", annotation_text="X-Class (Major)"
    )

    fig.update_yaxes(type="log", range=[-8, -3], title_text="X-Ray Flux (W/m²)")
    fig.update_xaxes(title_text="Time (UTC)")
    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig
