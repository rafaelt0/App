from typing import Final

import plotly.graph_objects as go


CHART_PRIMARY: Final = "#8b93ff"
CHART_SECONDARY: Final = "#4cc9f0"
CHART_ACCENT: Final = "#f5b544"
CHART_DANGER: Final = "#f2757a"
CHART_INFO: Final = "#e879c6"
CHART_POSITIVE: Final = "#3ecf8e"
CHART_TEXT: Final = "#f3f5f9"
CHART_MUTED: Final = "#9aa2b4"
CHART_GRID: Final = "#646e88"
CHART_BORDER: Final = "#2b313d"
CHART_SURFACE: Final = "#161a22"
CHART_DANGER_FILL: Final = "rgba(242, 117, 122, 0.16)"
CHART_PRIMARY_LIGHT: Final = "#a8afff"
CHART_PRIMARY_FILL: Final = "rgba(139, 147, 255, 0.10)"
CHART_PRIMARY_FILL_STRONG: Final = "rgba(139, 147, 255, 0.22)"
CHART_PRIMARY_TRACE: Final = "rgba(168, 175, 255, 0.32)"
CHART_SEQUENTIAL: Final = ((0.0, "#252a41"), (0.5, "#565fc8"), (1.0, "#e1e3ff"))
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
