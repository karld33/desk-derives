"""Mise en forme commune aux pages."""
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
GREY = "#8a8a8a"


def num(x, digits=0):
    """Nombre au format français."""
    text = f"{x:,.{digits}f}"
    if float(text.replace(",", "")) == 0:
        text = text.lstrip("-")
    return text.replace(",", " ").replace(".", ",")


def pct(x, digits=2):
    return num(x * 100, digits) + " %"


def show(fig, x, y, height=380, x_unit="", y_unit=""):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10), separators=", ",
        plot_bgcolor="white", paper_bgcolor="white", bargap=0.2,
        font=dict(color="#666666", size=13),
        legend=dict(orientation="h", y=1.1, x=0), hovermode="x unified")
    fig.update_xaxes(title=x, showgrid=False, linecolor="#cccccc", ticksuffix=x_unit)
    fig.update_yaxes(title=y, gridcolor="#ececec", zerolinecolor="#cccccc", ticksuffix=y_unit)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def line(x, y, name, color, **kwargs):
    return go.Scatter(x=x, y=y, name=name, mode="lines",
                      line=dict(color=color, width=2, **kwargs))
