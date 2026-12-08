from typing import Final

import plotly.graph_objects as go


CHART_PRIMARY: Final = "#847eff"
CHART_SECONDARY: Final = "#38bdf8"
CHART_ACCENT: Final = "#fbbf24"
CHART_DANGER: Final = "#f87171"
CHART_INFO: Final = "#e879c6"
CHART_POSITIVE: Final = "#2dd496"
CHART_TEXT: Final = "#f4f7fc"
CHART_MUTED: Final = "#8e9db5"
CHART_GRID: Final = "#39465e"
CHART_BORDER: Final = "#27344d"
CHART_SURFACE: Final = "#141c2b"
CHART_DANGER_FILL: Final = "rgba(248, 113, 113, 0.16)"
CHART_PRIMARY_LIGHT: Final = "#9e99ff"
CHART_PRIMARY_FILL: Final = "rgba(132, 126, 255, 0.11)"
CHART_PRIMARY_FILL_STRONG: Final = "rgba(132, 126, 255, 0.24)"
CHART_PRIMARY_TRACE: Final = "rgba(158, 153, 255, 0.34)"
CHART_SEQUENTIAL: Final = ((0.0, "#1f2248"), (0.5, "#554ed6"), (1.0, "#e2e0ff"))
CHART_COLORWAY: Final = (
    CHART_PRIMARY,
    CHART_SECONDARY,
    CHART_ACCENT,
    CHART_DANGER,
    CHART_INFO,
)

# Every surface colour the dark template supplied is set explicitly below, and
# the React chart strips `layout.template` (components/Chart.tsx). Passing an
# empty Template() stops Plotly from serializing its ~22 KB default template.
_EMPTY_TEMPLATE = go.layout.Template()


def _axis_style() -> dict:
    return dict(
        gridcolor=CHART_GRID,
        linecolor=CHART_BORDER,
        zerolinecolor=CHART_GRID,
        tickfont=dict(
            color=CHART_MUTED,
        ),
    )


def apply_plotly_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        template=_EMPTY_TEMPLATE,
        paper_bgcolor=CHART_SURFACE,
        plot_bgcolor=CHART_SURFACE,
        colorway=CHART_COLORWAY,
        font=dict(
            color=CHART_TEXT,
        ),
        xaxis=_axis_style(),
        yaxis=_axis_style(),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.3,
            xanchor="center",
            x=0.5,
            bgcolor=CHART_SURFACE,
            bordercolor=CHART_BORDER,
            borderwidth=1,
        ),
        hoverlabel=dict(
            bgcolor=CHART_SURFACE,
            bordercolor=CHART_BORDER,
            font=dict(color=CHART_TEXT),
        ),
        margin=dict(b=80),
    )
    return fig
