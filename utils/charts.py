from typing import Final

import plotly.graph_objects as go


CHART_PRIMARY: Final = "#6aa0ff"
CHART_SECONDARY: Final = "#38bdf8"
CHART_ACCENT: Final = "#f59e0b"
CHART_DANGER: Final = "#f05252"
CHART_INFO: Final = "#a78bfa"
CHART_POSITIVE: Final = "#22c55e"
CHART_TEXT: Final = "#fafafa"
CHART_MUTED: Final = "#a1a1aa"
CHART_GRID: Final = "#6b6b76"
CHART_BORDER: Final = "#38383f"
CHART_SURFACE: Final = "#18181c"
CHART_DANGER_FILL: Final = "rgba(240, 82, 82, 0.16)"
CHART_PRIMARY_LIGHT: Final = "#9fc2fe"
CHART_PRIMARY_FILL: Final = "rgba(106, 160, 255, 0.11)"
CHART_PRIMARY_FILL_STRONG: Final = "rgba(106, 160, 255, 0.24)"
CHART_PRIMARY_TRACE: Final = "rgba(159, 194, 254, 0.34)"
CHART_SEQUENTIAL: Final = ((0.0, "#14284b"), (0.5, "#4c7ed6"), (1.0, "#deeaff"))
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
