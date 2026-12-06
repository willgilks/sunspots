import pandas as pd
import requests
from shiny import App, render, ui


def get_sunspot_data():

    host = "services.swpc.noaa.gov"
    url = f"https://{host}/json/solar_regions.json"

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    df = pd.DataFrame(response.json())

    # Keep the most recent entry per active sunspot region
    latest = df.sort_values("observed_date").groupby("region").last().reset_index()

    # Select available columns safely
    cols = [
        c
        for c in ["region", "latitude", "longitude", "area", "num_spots", "mag_class"]
        if c in latest.columns
    ]
    return latest[cols]


app_ui = ui.page_fluid(
    ui.h2("Solar Activity Monitor & Predictor"),
    ui.input_action_button("refresh", "Refresh Live NOAA Data"),
    ui.output_data_frame("regions_table"),
)


def server(input, output, session):
    @render.data_frame
    def regions_table():
        input.refresh()
        return get_sunspot_data()


app = App(app_ui, server)
