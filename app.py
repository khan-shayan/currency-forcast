import os
import subprocess
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


st.set_page_config(
    page_title="Forex Prediction Dashboard",
    page_icon="USD",
    layout="wide",
)

st.title("Forex Prediction Dashboard")
st.caption("Uses pre-trained models from the local models folder.")

try:
    from autots import AutoTS
except ModuleNotFoundError:
    st.error("Missing dependency: `autots`.")
    st.markdown(
        "Install dependencies in the same Python environment used by Streamlit, then restart the app."
    )
    st.code("pip install -r requirements.txt")
    st.stop()


def detect_gpu() -> tuple[bool, str]:
    """
    Best-effort GPU detection for this runtime.
    Returns (available, detail).
    """
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            try:
                name = torch.cuda.get_device_name(0)
            except Exception:
                name = "CUDA device"
            return True, f"torch CUDA: {name}"
    except Exception:
        pass

    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            first_line = out.stdout.strip().splitlines()[0]
            return True, f"nvidia-smi: {first_line}"
    except Exception:
        pass

    return False, "No GPU detected"


GPU_AVAILABLE, GPU_DETAIL = detect_gpu()
TRAIN_DEVICE = "gpu" if GPU_AVAILABLE else "cpu"


OPTIONS = {
    "AUSTRALIAN DOLLAR": "AUSTRALIA - AUSTRALIAN DOLLAR/US$",
    "EURO": "EURO AREA - EURO/US$",
    "NEW ZEALAND DOLLAR": "NEW ZEALAND - NEW ZELAND DOLLAR/US$",
    "GREAT BRITAIN POUNDS": "UNITED KINGDOM - UNITED KINGDOM POUND/US$",
    "BRAZILIAN REAL": "BRAZIL - REAL/US$",
    "CANADIAN DOLLAR": "CANADA - CANADIAN DOLLAR/US$",
    "CHINESE YUAN": "CHINA - YUAN/US$",
    "HONG KONG DOLLAR": "HONG KONG - HONG KONG DOLLAR/US$",
    "INDIAN RUPEE": "INDIA - INDIAN RUPEE/US$",
    "KOREAN WON": "KOREA - WON/US$",
    "MEXICAN PESO": "MEXICO - MEXICAN PESO/US$",
    "SOUTH AFRICAN RAND": "SOUTH AFRICA - RAND/US$",
    "SINGAPORE DOLLAR": "SINGAPORE - SINGAPORE DOLLAR/US$",
    "DANISH KRONE": "DENMARK - DANISH KRONE/US$",
    "JAPANESE YEN": "JAPAN - YEN/US$",
    "MALAYSIAN RINGGIT": "MALAYSIA - RINGGIT/US$",
    "NORWEGIAN KRONE": "NORWAY - NORWEGIAN KRONE/US$",
    "SWEDEN KRONA": "SWEDEN - KRONA/US$",
    "SRILANKAN RUPEE": "SRI LANKA - SRI LANKAN RUPEE/US$",
    "SWISS FRANC": "SWITZERLAND - FRANC/US$",
    "NEW TAIWAN DOLLAR": "TAIWAN - NEW TAIWAN DOLLAR/US$",
    "THAI BAHT": "THAILAND - BAHT/US$",
}


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    paths = [
        os.path.join("data", "Foreign_Exchange_Rates.xls"),
        "Foreign_Exchange_Rates.xls",
    ]

    df = None
    for path in paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            break

    if df is None:
        return pd.DataFrame()

    df.replace("ND", np.nan, inplace=True)
    df.drop(columns=[c for c in ["Unnamed: 0", "Unnamed: 24"] if c in df.columns], inplace=True)

    for col in OPTIONS.values():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Time Serie"] = pd.to_datetime(df["Time Serie"], format="%d-%m-%Y", errors="coerce")
    df = df.dropna(subset=["Time Serie"]).sort_values("Time Serie")
    df = df.set_index("Time Serie")
    df = df.ffill()
    return df


def display_name_from_file(file_name: str) -> str:
    return file_name.replace("_model.pkl", "").replace("_", " ")


def build_model_index(models_dir: str = "models") -> dict:
    if not os.path.isdir(models_dir):
        return {}

    files = sorted(f for f in os.listdir(models_dir) if f.endswith("_model.pkl"))
    result = {}
    for f in files:
        name = display_name_from_file(f)
        result[name] = os.path.join(models_dir, f)
    return result


@st.cache_resource(show_spinner=False)
def load_model_bundle(model_path: str):
    return joblib.load(model_path)


def get_latest_date_for_col(data: pd.DataFrame, col_name: str):
    if data.empty or col_name not in data.columns:
        return None
    series = data[col_name].dropna()
    if series.empty:
        return None
    return series.index.max()


def model_trained_until(bundle) -> pd.Timestamp | None:
    trained_until = bundle.get("trained_until")
    if not trained_until:
        return None
    try:
        return pd.to_datetime(trained_until)
    except Exception:
        return None


def model_is_stale(bundle, data: pd.DataFrame, col_name: str) -> bool:
    latest = get_latest_date_for_col(data, col_name)
    if latest is None:
        return False
    trained = model_trained_until(bundle)
    if trained is None:
        return True
    return pd.Timestamp(trained).date() < pd.Timestamp(latest).date()


def train_and_save_model(display_name: str, data: pd.DataFrame, models_dir: str = "models", forecast_length: int = 60):
    col_name = OPTIONS[display_name]
    if col_name not in data.columns:
        raise ValueError(f"Column not found in data: {col_name}")

    train_df = data[[col_name]].dropna().reset_index()
    train_df.columns = ["Time Serie", col_name]
    if train_df.empty:
        raise ValueError(f"No training rows available for {display_name}")

    # AutoTS is primarily CPU-driven, but GPU-capable libraries (if present and
    # built with CUDA support) can be used by some internal candidates.
    # We keep this robust by defaulting to CPU-safe config and enabling
    # opportunistic acceleration when GPU is available.
    if GPU_AVAILABLE:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    print(f"[TRAIN] Starting model update for {display_name} (horizon={forecast_length})", flush=True)

    model = AutoTS(
        forecast_length=forecast_length,
        frequency="infer",
        ensemble="simple",
        drop_data_older_than_periods=4000,
        max_generations=4,
        num_validations=1,
        model_list="fast",
        n_jobs="auto",
        verbose=1,
    )
    model = model.fit(train_df, date_col="Time Serie", value_col=col_name, id_col=None)

    best_name = getattr(model, "best_model_name", "unknown")
    safe_name = display_name.replace(" ", "_")
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, f"{safe_name}_model.pkl")

    latest_date = train_df["Time Serie"].max()
    bundle = {
        "model": model,
        "col_name": col_name,
        "best_model": best_name,
        "metrics": {},
        "trained_until": pd.Timestamp(latest_date).date().isoformat(),
    }
    joblib.dump(bundle, model_path)
    print(f"[TRAIN] Completed model update for {display_name} -> {model_path}", flush=True)
    return model_path, best_name, bundle["trained_until"]


def align_forecast_index_to_latest_data(forecast: pd.DataFrame, data: pd.DataFrame, col_name: str) -> pd.DataFrame:
    """
    Keep saved model forecast values unchanged, but shift forecast dates so they
    start from the next business day after the latest known historical date.
    """
    if forecast.empty or data.empty or col_name not in data.columns:
        return forecast

    latest_known_date = data[col_name].dropna().index.max()
    if pd.isna(latest_known_date):
        return forecast

    new_index = pd.bdate_range(start=latest_known_date + pd.Timedelta(days=1), periods=len(forecast))
    aligned = forecast.copy()
    aligned.index = new_index
    return aligned


def predict_bundle(bundle, data: pd.DataFrame | None = None):
    model = bundle["model"]
    col_name = bundle.get("col_name")

    prediction = model.predict()
    fc = prediction.forecast.copy()

    if col_name and col_name in fc.columns:
        out = fc[[col_name]].copy()
        out.columns = ["Forecast"]
    else:
        out = fc.copy()
        if out.shape[1] == 1:
            out.columns = ["Forecast"]

    if data is not None and isinstance(data, pd.DataFrame):
        out = align_forecast_index_to_latest_data(out, data, col_name)
    return out


model_index = build_model_index("models")
if not model_index:
    st.error("No pre-trained model files found in models/. Expected *_model.pkl files.")
    st.stop()

available_currencies = sorted(model_index.keys())

with st.sidebar:
    st.subheader("Models")
    st.write(f"Found {len(available_currencies)} model files")
    st.caption(f"Training device profile: {TRAIN_DEVICE.upper()}")
    st.caption(GPU_DETAIL)
    for ccy in available_currencies:
        st.write(f"- {ccy}")


tab_forecast, tab_dashboard = st.tabs(["Forecast", "Model Dashboard"])


with tab_forecast:
    st.subheader("Generate Forecast")

    selected = st.selectbox("Currency", available_currencies, key="forecast_currency")
    path = model_index[selected]

    bundle = None
    load_err = None
    data = load_data()
    try:
        bundle = load_model_bundle(path)
    except Exception as exc:
        load_err = str(exc)

    if load_err:
        st.error("Failed to load selected model.")
        st.code(load_err)
    else:
        if not isinstance(bundle, dict) or "model" not in bundle:
            st.error("Unexpected model format. Expected a dict with a model key.")
        else:
            col_name = bundle.get("col_name")
            latest_date = get_latest_date_for_col(data, col_name) if col_name else None
            stale = model_is_stale(bundle, data, col_name) if col_name else False
            trained_until = model_trained_until(bundle)

            st.markdown("#### Model Freshness")
            cfs1, cfs2, cfs3 = st.columns(3)
            cfs1.metric("Latest data date", latest_date.date().isoformat() if latest_date is not None else "unknown")
            cfs2.metric("Model trained until", trained_until.date().isoformat() if trained_until is not None else "missing")
            cfs3.metric("Status", "stale" if stale else "up-to-date")

            if stale:
                st.warning("Model is stale vs current dataset. Update it once to avoid repeated retraining.")
            if st.button("Update selected model from latest data", key="update_selected_model"):
                progress = st.progress(0, text=f"Preparing training for {selected}...")
                status = st.empty()
                try:
                    progress.progress(15, text=f"Preparing training data for {selected}...")
                    status.info("Training has started. AutoTS progress should appear in terminal logs.")

                    progress.progress(35, text=f"Fitting AutoTS model for {selected}...")
                    model_path, best_name, trained_until_str = train_and_save_model(selected, data)

                    progress.progress(85, text=f"Saving updated model for {selected}...")
                    load_model_bundle.clear()
                    progress.progress(100, text="Done.")
                    st.success(f"Saved updated model: {model_path} | best={best_name} | trained_until={trained_until_str}")
                    st.rerun()
                except Exception as exc:
                    st.error("Model update failed.")
                    st.code(str(exc))

            full_forecast = pd.DataFrame()
            pred_err = None
            try:
                full_forecast = predict_bundle(bundle, data=data)
            except Exception as exc:
                pred_err = str(exc)

            if pred_err:
                st.error("Prediction failed for selected model.")
                st.code(pred_err)
            elif full_forecast.empty:
                st.warning("Model produced an empty forecast.")
            else:
                max_horizon = len(full_forecast)
                horizon = st.slider(
                    "Forecast horizon to display",
                    min_value=1,
                    max_value=max_horizon,
                    value=min(30, max_horizon),
                )

                forecast = full_forecast.head(horizon)
                best_name = getattr(bundle["model"], "best_model_name", bundle.get("best_model", "unknown"))
                st.caption(f"Best model: {best_name} | Stored horizon: {max_horizon}")

                history = pd.Series(dtype="float64")
                if not data.empty and col_name in data.columns:
                    history = data[col_name].dropna().tail(120)

                fig, ax = plt.subplots(figsize=(13, 4))
                if not history.empty:
                    ax.plot(history.index, history.values, label="History (last 120)", linewidth=1.5)
                    ax.axvline(history.index[-1], color="gray", linestyle=":", linewidth=1)
                ax.plot(forecast.index, forecast.iloc[:, 0].values, label="Forecast", linestyle="--", marker="o", markersize=3)
                ax.set_title(f"{selected} Forecast")
                ax.set_ylabel("Exchange Rate")
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)

                out = forecast.copy()
                out.index.name = "Date"
                if "Forecast" in out.columns:
                    out["Forecast"] = out["Forecast"].round(6)
                st.dataframe(out, width="stretch")

                csv = out.to_csv().encode("utf-8")
                st.download_button(
                    "Download forecast CSV",
                    data=csv,
                    file_name=f"{selected.replace(' ', '_')}_forecast.csv",
                    mime="text/csv",
                )

                if not history.empty:
                    st.caption(
                        f"Latest known date in dataset: {history.index.max().date()} | "
                        f"Forecast starts: {pd.to_datetime(out.index.min()).date()} "
                        f"(dates aligned; model not retrained)"
                    )


with tab_dashboard:
    st.subheader("Model Inventory and Metrics")

    rows = []
    data = load_data()
    for ccy in available_currencies:
        row = {
            "currency": ccy,
            "model_file": os.path.basename(model_index[ccy]),
            "best_model": "",
            "RMSE": None,
            "MAE": None,
            "MAPE": None,
            "status": "ok",
        }

        try:
            b = load_model_bundle(model_index[ccy])
            m = b.get("model")
            col_name = b.get("col_name")
            stale = model_is_stale(b, data, col_name) if col_name else False
            row["best_model"] = getattr(m, "best_model_name", b.get("best_model", ""))
            metrics = b.get("metrics", {})
            if isinstance(metrics, dict):
                row["RMSE"] = metrics.get("RMSE")
                row["MAE"] = metrics.get("MAE")
                row["MAPE"] = metrics.get("MAPE")
            row["trained_until"] = b.get("trained_until", "")
            row["status"] = "stale" if stale else "ok"
        except Exception:
            row["status"] = "load_error"
            row["trained_until"] = ""

        rows.append(row)

    inv = pd.DataFrame(rows)
    if "RMSE" in inv.columns:
        inv = inv.sort_values(by=["status", "RMSE"], na_position="last")

    st.dataframe(inv, width="stretch")

    stale_models = inv[inv["status"] == "stale"]["currency"].tolist() if not inv.empty else []
    if stale_models:
        st.warning(f"Stale models found: {len(stale_models)}")
        if st.button("Update all stale models", key="update_all_stale_models"):
            failures = []
            progress = st.progress(0, text="Starting batch model update...")
            status = st.empty()
            for i, ccy in enumerate(stale_models, start=1):
                try:
                    status.info(f"Training {ccy} ({i}/{len(stale_models)})... check terminal for AutoTS details.")
                    train_and_save_model(ccy, data)
                except Exception:
                    failures.append(ccy)
                progress.progress(i / len(stale_models), text=f"Processed {i}/{len(stale_models)} models")
            load_model_bundle.clear()
            if failures:
                st.error("Some models failed to update: " + ", ".join(failures))
            else:
                st.success("All stale models updated.")
            st.rerun()

    ok_inv = inv[inv["status"] == "ok"]
    if not ok_inv.empty and ok_inv["RMSE"].notna().any():
        st.subheader("RMSE by Currency")
        chart = ok_inv[["currency", "RMSE"]].dropna().set_index("currency")
        st.bar_chart(chart)

    st.subheader("Multi-Currency Comparison")
    st.caption("Compare forecast curves from multiple pre-trained models.")

    default_selection = available_currencies[: min(3, len(available_currencies))]
    compare_currencies = st.multiselect(
        "Select currencies to compare",
        options=available_currencies,
        default=default_selection,
        key="compare_currencies",
    )

    normalize = st.checkbox(
        "Normalize each series to 100 at first forecast point",
        value=True,
        key="compare_normalize",
    )

    if compare_currencies:
        compare_forecasts = {}
        min_horizon = None
        failed = []

        for ccy in compare_currencies:
            try:
                b = load_model_bundle(model_index[ccy])
                f = predict_bundle(b, data=data)
                if not f.empty:
                    series = f.iloc[:, 0].rename(ccy)
                    compare_forecasts[ccy] = series
                    if min_horizon is None:
                        min_horizon = len(series)
                    else:
                        min_horizon = min(min_horizon, len(series))
                else:
                    failed.append(ccy)
            except Exception:
                failed.append(ccy)

        if failed:
            st.warning("Failed to load or predict for: " + ", ".join(failed))

        if compare_forecasts and min_horizon and min_horizon > 0:
            compare_horizon = st.slider(
                "Comparison horizon",
                min_value=1,
                max_value=int(min_horizon),
                value=min(30, int(min_horizon)),
                key="compare_horizon",
            )

            compare_df = pd.DataFrame(
                {k: v.head(compare_horizon).values for k, v in compare_forecasts.items()},
                index=next(iter(compare_forecasts.values())).head(compare_horizon).index,
            )

            if normalize:
                compare_df = compare_df.apply(
                    lambda col: (col / col.iloc[0] * 100.0) if col.iloc[0] != 0 else col,
                    axis=0,
                )
                st.line_chart(compare_df)
                st.caption("Index base = 100 at first displayed forecast date.")
            else:
                st.line_chart(compare_df)

            st.dataframe(compare_df, width="stretch")
        elif not failed:
            st.info("No forecast data available for the selected currencies.")
