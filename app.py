import io
from datetime import datetime, timezone

import pandas as pd
from shiny import App, reactive, render, ui
from shinywidgets import output_widget, render_widget

from charts import build_xray_figure
from data_service import (
    flux_to_flare_label,
    get_sunspot_and_risk_data,
    get_xray_flux,
)

app_ui = ui.page_fillable(
    ui.div(
        ui.h2("Solar Flare Risk Monitor & ML Predictor", class_="mb-1"),
        ui.p(
            "Live GOES X-ray monitoring and 24-hour M/X-class flare probabilities powered by NOAA SWPC data and a calibrated Random Forest model.",
            class_="text-muted mb-3",
        ),
        class_="pt-2",
    ),
    ui.layout_columns(
        ui.value_box(
            "Current X-Ray Level",
            ui.output_text("kpi_current_flux"),
            ui.output_text("kpi_peak_flux"),
            theme="primary",
        ),
        ui.value_box(
            "Highest-Risk Region (Next 24h)",
            ui.output_text("kpi_top_region"),
            ui.output_text("kpi_top_region_detail"),
            theme="warning",
        ),
        ui.value_box(
            "Active Sunspot Regions",
            ui.output_text("kpi_region_count"),
            ui.output_text("kpi_last_updated"),
            theme="secondary",
        ),
        col_widths=[4, 4, 4],
    ),
    ui.div(
        ui.input_action_button(
            "refresh", "Refresh Live Data", class_="btn-primary me-2"
        ),
        ui.download_button(
            "download_csv", "Download Forecast CSV", class_="btn-outline-secondary"
        ),
        class_="my-2",
    ),
    ui.accordion(
        ui.accordion_panel(
            "How to Read This Dashboard (Quick Guide)",
            ui.markdown(
                """
                * **Flare Classes (C, M, X):** Measure peak X-ray brightness. **C-class** flares are minor; **M-class** flares can cause brief radio blackouts; **X-class** flares are major eruptions capable of triggering strong geomagnetic storms and auroras.
                * **ML M/X Risk (%):** Your trained model's calibrated percentage chance that a specific sunspot region will produce an M- or X-class flare within the next 24 hours.
                * **Magnetic Class:** Twisted magnetic fields (`Beta-Gamma` and `Beta-Gamma-Delta`) store far more energy and produce the majority of major flares compared to simple `Alpha` or `Beta` spots.
                * **Area (MH):** Sunspot size measured in millionths of the Sun's visible hemisphere.
                """
            ),
        ),
        open=False,
        class_="mb-3",
    ),
    ui.layout_columns(
        ui.card(
            ui.card_header("Live GOES X-Ray Flux & 6-Hour Background Trend"),
            output_widget("xray_plot"),
            ui.card_footer(
                "Solid line shows observed 1-minute X-ray flux (0.1–0.8 nm). The dashed purple line projects the recent 3-hour baseline trend into the shaded 6-hour forecast window.",
                class_="text-muted small",
            ),
        ),
        ui.card(
            ui.card_header(
                "Active Sunspot Regions: ML Model vs. NOAA Official Forecast"
            ),
            ui.output_data_frame("regions_table"),
            ui.card_footer(
                "Sorted highest-to-lowest by ML 24-hour M/X flare probability. Click 'Download Forecast CSV' above to export.",
                class_="text-muted small",
            ),
        ),
        col_widths=[6, 6],
    ),
)


def server(input, output, session):
    @reactive.calc
    def regions_df() -> pd.DataFrame:
        input.refresh()
        return get_sunspot_and_risk_data()

    @reactive.calc
    def xray_df() -> pd.DataFrame:
        input.refresh()
        return get_xray_flux()

    @render.text
    def kpi_current_flux():
        df = xray_df()
        return "N/A" if df.empty else flux_to_flare_label(df["flux"].iloc[-1])

    @render.text
    def kpi_peak_flux():
        df = xray_df()
        return (
            "24h Peak: N/A"
            if df.empty
            else f"24h Peak: {flux_to_flare_label(df['flux'].max())}"
        )

    @render.text
    def kpi_top_region():
        df = regions_df()
        if df.empty:
            return "None"
        top = df.iloc[0]
        return f"AR {top['Region ID']} ({top['ML M/X Risk (%)']}%)"

    @render.text
    def kpi_top_region_detail():
        df = regions_df()
        if df.empty:
            return "No active regions"
        top = df.iloc[0]
        return f"{top['Risk Level']} • {top['Magnetic Class']}"

    @render.text
    def kpi_region_count():
        return f"{len(regions_df())} Regions"

    @render.text
    def kpi_last_updated():
        input.refresh()
        return f"Updated {datetime.now(timezone.utc).strftime('%H:%M UTC')}"

    @render_widget
    def xray_plot():
        return build_xray_figure(xray_df())

    @render.data_frame
    def regions_table():
        return render.DataGrid(regions_df(), width="100%")

    @render.download(
        filename=lambda: (
            f"solar_flare_forecast_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M')}.csv"
        )
    )
    def download_csv():
        buf = io.StringIO()
        regions_df().to_csv(buf, index=False)
        yield buf.getvalue()


app = App(app_ui, server)
