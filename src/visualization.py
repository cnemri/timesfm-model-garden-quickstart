import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import datetime


class Visualizer:
    """A helper class to visualize time series forecasts."""

    def __init__(self, nrows, ncols):
        self.ncols = ncols
        self.num_images = nrows * ncols
        self.fig, self.axes = plt.subplots(
            nrows, ncols, figsize=(ncols * 5, nrows * 3)
        )
        if self.num_images > 1:
            self.axes = self.axes.flatten()
        else:
            self.axes = [self.axes]
        self.index = 0

    def visualize_forecast(
        self,
        context: list[float],
        horizon_mean: list[float],
        timestamps: list[datetime.date],
        ground_truth: list[float] | None = None,
        horizon_lower: list[float] | None = None,
        horizon_upper: list[float] | None = None,
        ylabel: str | None = None,
        title: str | None = None,
    ):
        """Plots a single forecast against its context and ground truth using dates."""
        if self.index >= self.num_images:
            print("Visualizer is full. Cannot add more plots.")
            return

        ax = self.axes[self.index]
        
        context_dates = timestamps[:len(context)]
        horizon_dates = timestamps[len(context):]

        # Plot context
        ax.plot(
            context_dates,
            context,
            color="tab:cyan",
            label="context",
        )

        # Plot forecast
        ax.plot(
            horizon_dates,
            horizon_mean,
            color="tab:red",
            label="forecast",
        )

        # Plot ground truth if available
        if ground_truth:
            ax.plot(
                horizon_dates,
                ground_truth,
                color="tab:purple",
                label="ground truth",
            )

        # Plot confidence intervals if available
        if horizon_upper and horizon_lower:
            ax.plot(
                horizon_dates,
                horizon_upper,
                color="tab:orange",
                linestyle="--",
                label="forecast, upper",
            )
            ax.plot(
                horizon_dates,
                horizon_lower,
                color="tab:orange",
                linestyle=":",
                label="forecast, lower",
            )
            ax.fill_between(
                horizon_dates,
                horizon_upper,
                horizon_lower,
                color="tab:orange",
                alpha=0.2,
            )

        if ylabel:
            ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        
        # Format the x-axis to show dates nicely
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        self.fig.autofmt_xdate() # Auto-rotate date labels

        ax.set_xlabel("Date")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        self.index += 1

    def show(self):
        """Displays the plots."""
        self.fig.tight_layout(pad=3.0)
        plt.show()
