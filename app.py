
import streamlit as st
import tempfile
import os
import subprocess
import imageio_ffmpeg
import pandas as pd
import plotly.express as px

from video_detector import detect_objects_in_video


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Real-Time Vehicle Detection",
    page_icon="🚗",
    layout="wide"
)


# ==========================================
# CUSTOM DASHBOARD STYLING
# ==========================================

st.markdown("""
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }

        h1 {
            color: #1565C0;
            font-weight: 700;
        }

        h2, h3 {
            color: #263238;
        }

        div[data-testid="stMetric"] {
            background-color: #F5F9FF;
            border: 1px solid #DCE8F5;
            padding: 18px;
            border-radius: 12px;
        }

        div[data-testid="stMetricLabel"] {
            color: #455A64;
        }

        div[data-testid="stMetricValue"] {
            color: #1565C0;
            font-weight: 700;
        }
    </style>
""", unsafe_allow_html=True)


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.html("""
<div style="
    background: linear-gradient(120deg, #0D47A1, #1976D2);
    padding: 30px;
    border-radius: 15px;
    margin-bottom: 25px;
">
    <h1 style="
        color: white;
        margin: 0 0 8px 0;
        font-size: 32px;
    ">
        🚗 AI-Based Traffic Monitoring System
    </h1>

    <p style="
        color: #E3F2FD;
        font-size: 16px;
        margin: 0;
    ">
        Real-Time Vehicle Detection, Tracking and Traffic Analytics
    </p>
</div>
""")

st.caption("Powered by Python · YOLO · OpenCV · Streamlit")


# ==========================================
# SESSION STATE INITIALIZATION
# ==========================================

if "results" not in st.session_state:
    st.session_state.results = None

if "h264_video_path" not in st.session_state:
    st.session_state.h264_video_path = None


# ==========================================
# VIDEO UPLOAD
# ==========================================

st.subheader("📁 Upload Traffic Video")

uploaded_video = st.file_uploader(
    "Choose a traffic video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_video is not None:

    st.success("Video uploaded successfully!")

    st.video(uploaded_video)


# ==========================================
# VIDEO PROCESSING
# ==========================================

if uploaded_video is not None:

    if st.button("Process Video"):

        # Clear previous results
        st.session_state.results = None
        st.session_state.h264_video_path = None

        temp_video_path = None

        try:

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_video:

                temp_video.write(uploaded_video.getbuffer())

                temp_video_path = temp_video.name

            with st.spinner("Processing video... Please wait."):

                results = detect_objects_in_video(temp_video_path)

            # ==========================================
            # H264 VIDEO CONVERSION
            # ==========================================

            with st.spinner("Preparing browser-compatible video..."):

                output_path = results["output_path"]

                if not os.path.exists(output_path):
                    raise FileNotFoundError(
                        "Processed video was not generated."
                    )

                h264_video_path = (
                    os.path.splitext(output_path)[0] + "_h264.mp4"
                )

                ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

                command = [
                    ffmpeg_path,
                    "-y",
                    "-i", output_path,
                    "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    h264_video_path
                ]

                subprocess.run(
                    command,
                    check=True,
                    capture_output=True
                )

                # Save successful processing results
                st.session_state.results = results
                st.session_state.h264_video_path = h264_video_path

            st.success("Video processing completed successfully!")

        except Exception as e:

            st.session_state.results = None
            st.session_state.h264_video_path = None

            st.error(f"Error processing video: {e}")

        finally:

            if (
                temp_video_path is not None
                and os.path.exists(temp_video_path)
            ):
                os.remove(temp_video_path)


# ==========================================
# DISPLAY ANALYTICS DASHBOARD
# ==========================================

if st.session_state.results is not None:

    results = st.session_state.results

    st.divider()

    st.subheader("📊 Traffic Analytics Dashboard")


    # ==========================================
    # COMMON ANALYTICS CALCULATIONS
    # ==========================================

    video_duration = results.get("video_duration_seconds", 0)

    vehicle_count = results["vehicle_count"]

    upward_count = results["upward_count"]

    downward_count = results["downward_count"]

    duration_minutes = (
        video_duration / 60
        if video_duration > 0
        else 0
    )

    if duration_minutes > 0:

        flow_rate = vehicle_count / duration_minutes

        upward_flow_rate = upward_count / duration_minutes

        downward_flow_rate = downward_count / duration_minutes

    else:

        flow_rate = 0

        upward_flow_rate = 0

        downward_flow_rate = 0


    # ==========================================
    # TRAFFIC FLOW LEVEL CLASSIFICATION
    # ==========================================

    LOW_FLOW_THRESHOLD = 10

    HIGH_FLOW_THRESHOLD = 25

    if duration_minutes <= 0:

        flow_level = "Unavailable"

    elif flow_rate < LOW_FLOW_THRESHOLD:

        flow_level = "Low Flow"

    elif flow_rate < HIGH_FLOW_THRESHOLD:

        flow_level = "Moderate Flow"

    else:

        flow_level = "High Flow"


    # ==========================================
    # DASHBOARD NAVIGATION TABS
    # ==========================================

    tab1, tab2, tab3 = st.tabs([
        "📊 Traffic Overview",
        "🚘 Vehicle Analytics",
        "🎬 Processed Video"
    ])


    # ==========================================
    # TAB 1: TRAFFIC OVERVIEW
    # ==========================================

    with tab1:

        st.subheader("Traffic Overview")

        # ==========================================
        # MAIN TRAFFIC METRICS
        # ==========================================

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Total Vehicles",
                vehicle_count
            )

        with col2:
            st.metric(
                "Upward Vehicles",
                upward_count
            )

        with col3:
            st.metric(
                "Downward Vehicles",
                downward_count
            )

        with col4:
            st.metric(
                "Dominant Direction",
                results["dominant_direction"]
            )


        # ==========================================
        # DIRECTION-WISE TRAFFIC COMPARISON
        # ==========================================

        st.divider()

        st.subheader("↕️ Direction-Wise Traffic Comparison")

        direction_data = pd.DataFrame({
            "Direction": ["Upward", "Downward"],
            "Vehicle Count": [
                upward_count,
                downward_count
            ]
        })

        direction_fig = px.bar(
            direction_data,
            x="Direction",
            y="Vehicle Count",
            color="Direction",
            color_discrete_map={
                "Upward": "#2196F3",
                "Downward": "#FF9800"
            },
            text="Vehicle Count",
            title="Upward vs Downward Traffic"
        )

        direction_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Vehicles: %{y}"
                "<extra></extra>"
            )
        )

        direction_fig.update_layout(
            height=450,
            xaxis_title="Traffic Direction",
            yaxis_title="Number of Vehicles",
            showlegend=False,
            yaxis=dict(rangemode="tozero")
        )

        st.plotly_chart(
            direction_fig,
            use_container_width=True
        )


        # ==========================================
        # VEHICLE FLOW RATE
        # ==========================================

        st.divider()

        st.subheader("🚦 Vehicle Flow Rate")

        if duration_minutes > 0:

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Video Duration",
                    f"{duration_minutes:.2f} minutes"
                )

            with col2:
                st.metric(
                    "Vehicle Flow Rate",
                    f"{flow_rate:.2f} vehicles/min"
                )

            with col3:
                st.metric(
                    "Traffic Flow Level",
                    flow_level
                )

            st.caption(
                "Flow-level thresholds are provisional demonstration "
                "values and should be calibrated for the target road."
            )

        else:

            st.warning(
                "Unable to calculate vehicle flow rate. "
                "Video duration is unavailable."
            )


        # ==========================================
        # DIRECTION-WISE FLOW RATE METRICS
        # ==========================================

        st.divider()

        st.subheader("↕️ Direction-Wise Vehicle Flow Rate")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Upward Flow Rate",
                f"{upward_flow_rate:.2f} vehicles/min"
                if duration_minutes > 0 else "Unavailable"
            )

        with col2:

            st.metric(
                "Downward Flow Rate",
                f"{downward_flow_rate:.2f} vehicles/min"
                if duration_minutes > 0 else "Unavailable"
            )


        # ==========================================
        # INTERACTIVE DIRECTION-WISE FLOW RATE CHART
        # ==========================================

        st.subheader("📈 Interactive Flow Rate Comparison")

        if duration_minutes > 0:

            flow_rate_data = pd.DataFrame({
                "Direction": ["Upward", "Downward"],
                "Flow Rate": [
                    upward_flow_rate,
                    downward_flow_rate
                ]
            })

            flow_rate_fig = px.bar(
                flow_rate_data,
                x="Direction",
                y="Flow Rate",
                color="Direction",
                color_discrete_map={
                    "Upward": "#2196F3",
                    "Downward": "#FF9800"
                },
                text="Flow Rate",
                title="Upward vs Downward Vehicle Flow Rate"
            )

            flow_rate_fig.update_traces(
                texttemplate="%{y:.2f}",
                textposition="outside",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Flow Rate: %{y:.2f} vehicles/min"
                    "<extra></extra>"
                )
            )

            flow_rate_fig.update_layout(
                height=450,
                xaxis_title="Traffic Direction",
                yaxis_title="Vehicles per Minute",
                showlegend=False,
                yaxis=dict(rangemode="tozero")
            )

            st.plotly_chart(
                flow_rate_fig,
                use_container_width=True
            )

        else:

            st.info(
                "Flow-rate comparison is unavailable "
                "because video duration is zero."
            )


        # ==========================================
        # TRAFFIC DIRECTION PERCENTAGES
        # ==========================================

        st.divider()

        st.subheader("📊 Traffic Direction Percentages")

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Upward Traffic",
                f"{results['upward_percentage']}%"
            )

        with col2:

            st.metric(
                "Downward Traffic",
                f"{results['downward_percentage']}%"
            )


        # ==========================================
        # TRAFFIC DIRECTION DONUT CHART
        # ==========================================

        st.divider()

        st.subheader("🍩 Traffic Direction Distribution")

        if vehicle_count > 0:

            direction_percentage_fig = px.pie(
                direction_data,
                names="Direction",
                values="Vehicle Count",
                hole=0.55,
                color="Direction",
                color_discrete_map={
                    "Upward": "#2196F3",
                    "Downward": "#FF9800"
                },
                title="Traffic Flow Percentage"
            )

            direction_percentage_fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Vehicles: %{value}<br>"
                    "Traffic Share: %{percent}"
                    "<extra></extra>"
                )
            )

            direction_percentage_fig.update_layout(
                height=450,
                showlegend=True
            )

            st.plotly_chart(
                direction_percentage_fig,
                use_container_width=True
            )

        else:

            st.info("No vehicles crossed the counting line.")



    # ==========================================
    # TAB 2: VEHICLE ANALYTICS
    # ==========================================

    with tab2:

        st.subheader("🚘 Vehicle-Type Distribution")

        vehicle_data = results["total_class_counts"]

        # ==========================================
        # VEHICLE COUNT METRICS
        # ==========================================

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "Cars",
                vehicle_data["car"]
            )

        with col2:
            st.metric(
                "Trucks",
                vehicle_data["truck"]
            )

        with col3:
            st.metric(
                "Buses",
                vehicle_data["bus"]
            )

        with col4:
            st.metric(
                "Motorcycles",
                vehicle_data["motorcycle"]
            )


        # ==========================================
        # VEHICLE DISTRIBUTION BAR CHART
        # ==========================================

        st.divider()

        st.subheader("📈 Vehicle Distribution Chart")

        chart_data = pd.DataFrame({
            "Vehicle Type": list(vehicle_data.keys()),
            "Count": list(vehicle_data.values())
        })

        vehicle_bar_fig = px.bar(
            chart_data,
            x="Vehicle Type",
            y="Count",
            color="Vehicle Type",
            text="Count",
            title="Vehicle Count by Type",
            color_discrete_sequence=[
                "#2196F3",
                "#FF9800",
                "#9C27B0",
                "#4CAF50"
            ]
        )

        vehicle_bar_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Vehicles: %{y}"
                "<extra></extra>"
            )
        )

        vehicle_bar_fig.update_layout(
            height=450,
            showlegend=False,
            yaxis=dict(rangemode="tozero"),
            xaxis_title="Vehicle Type",
            yaxis_title="Vehicle Count"
        )

        st.plotly_chart(
            vehicle_bar_fig,
            use_container_width=True
        )


        # ==========================================
        # VEHICLE TYPE PERCENTAGE BAR CHART
        # ==========================================

        st.divider()

        st.subheader("📊 Vehicle-Type Percentage Distribution")

        class_percentage_data = pd.DataFrame({
            "Vehicle Type": list(results["class_percentages"].keys()),
            "Percentage": list(results["class_percentages"].values())
        })

        class_percentage_fig = px.bar(
            class_percentage_data,
            x="Vehicle Type",
            y="Percentage",
            color="Vehicle Type",
            text="Percentage",
            title="Vehicle-Type Percentage",
            color_discrete_sequence=[
                "#2196F3",
                "#FF9800",
                "#9C27B0",
                "#4CAF50"
            ]
        )

        class_percentage_fig.update_traces(
            texttemplate="%{y:.2f}%",
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Percentage: %{y:.2f}%"
                "<extra></extra>"
            )
        )

        class_percentage_fig.update_layout(
            height=450,
            showlegend=False,
            yaxis=dict(
                rangemode="tozero",
                title="Percentage (%)"
            )
        )

        st.plotly_chart(
            class_percentage_fig,
            use_container_width=True
        )


        # ==========================================
        # INTERACTIVE VEHICLE DISTRIBUTION DONUT
        # ==========================================

        st.divider()

        st.subheader("🍩 Vehicle Distribution Donut Chart")

        if sum(vehicle_data.values()) > 0:

            vehicle_donut_fig = px.pie(
                names=list(vehicle_data.keys()),
                values=list(vehicle_data.values()),
                hole=0.55,
                title="Vehicle-Type Distribution",
                color_discrete_sequence=[
                    "#2196F3",
                    "#FF9800",
                    "#9C27B0",
                    "#4CAF50"
                ]
            )

            vehicle_donut_fig.update_traces(
                textposition="inside",
                textinfo="percent+label",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Vehicles: %{value}<br>"
                    "Share: %{percent}"
                    "<extra></extra>"
                )
            )

            vehicle_donut_fig.update_layout(
                height=450,
                showlegend=True
            )

            st.plotly_chart(
                vehicle_donut_fig,
                use_container_width=True
            )

        else:

            st.info("No vehicles were detected.")


        # ==========================================
        # TRAFFIC INSIGHTS SUMMARY
        # ==========================================

        st.divider()

        st.subheader("💡 Traffic Insights Summary")

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Most Common Vehicle",
                results["most_common_vehicle"].capitalize()
            )

        with col2:

            st.metric(
                "Dominant Direction",
                results["dominant_direction"]
            )

        with col3:

            st.metric(
                "Traffic Difference",
                results["traffic_difference"]
            )


        # ==========================================
        # VEHICLE-WISE DIRECTIONAL TRAFFIC ANALYSIS
        # ==========================================

        st.divider()

        st.subheader("🚦 Vehicle-Wise Directional Analysis")

        upward_data = results["upward_class_counts"]

        downward_data = results["downward_class_counts"]

        directional_vehicle_data = pd.DataFrame({

            "Vehicle Type": [
                "Car", "Truck", "Bus", "Motorcycle",
                "Car", "Truck", "Bus", "Motorcycle"
            ],

            "Direction": [
                "Upward", "Upward", "Upward", "Upward",
                "Downward", "Downward", "Downward", "Downward"
            ],

            "Vehicle Count": [
                upward_data["car"],
                upward_data["truck"],
                upward_data["bus"],
                upward_data["motorcycle"],

                downward_data["car"],
                downward_data["truck"],
                downward_data["bus"],
                downward_data["motorcycle"]
            ]
        })

        directional_vehicle_fig = px.bar(
            directional_vehicle_data,
            x="Vehicle Type",
            y="Vehicle Count",
            color="Direction",
            barmode="group",
            text="Vehicle Count",
            color_discrete_map={
                "Upward": "#2196F3",
                "Downward": "#FF9800"
            },
            title="Vehicle Type vs Traffic Direction"
        )

        directional_vehicle_fig.update_traces(
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Direction: %{fullData.name}<br>"
                "Vehicles: %{y}"
                "<extra></extra>"
            )
        )

        directional_vehicle_fig.update_layout(
            height=500,
            xaxis_title="Vehicle Type",
            yaxis_title="Number of Vehicles",
            yaxis=dict(rangemode="tozero")
        )

        st.plotly_chart(
            directional_vehicle_fig,
            use_container_width=True
        )



    # ==========================================
    # TAB 3: PROCESSED VIDEO AND DOWNLOADS
    # ==========================================

    with tab3:

        st.subheader("🎬 Processed Traffic Video")

        h264_video_path = st.session_state.h264_video_path

        if (
            h264_video_path is not None
            and os.path.exists(h264_video_path)
        ):

            st.video(h264_video_path)

            with open(h264_video_path, "rb") as video_file:

                st.download_button(
                    label="⬇️ Download Processed Video",
                    data=video_file.read(),
                    file_name="processed_traffic_video.mp4",
                    mime="video/mp4"
                )

        else:

            st.error("Processed video not found!")


        # ==========================================
        # DOWNLOAD TRAFFIC ANALYTICS REPORT
        # ==========================================

        st.divider()

        st.subheader("📄 Download Traffic Analytics Report")

        # Get analytics results

        vehicle_data = results["total_class_counts"]

        upward_data = results["upward_class_counts"]

        downward_data = results["downward_class_counts"]

        percentage_data = results["class_percentages"]


        # Prepare report data

        report_data = pd.DataFrame([

            ["Overall", "Video Duration (Seconds)", video_duration],

            ["Overall", "Video Duration (Minutes)", round(duration_minutes, 2)],

            ["Overall", "Total Vehicles", vehicle_count],

            ["Overall", "Vehicle Flow Rate", round(flow_rate, 2)],

            ["Overall", "Traffic Flow Level", flow_level],

            ["Direction", "Upward Vehicles", upward_count],

            ["Direction", "Downward Vehicles", downward_count],

            ["Direction", "Upward Traffic (%)", results["upward_percentage"]],

            ["Direction", "Downward Traffic (%)", results["downward_percentage"]],

            ["Direction", "Upward Flow Rate", round(upward_flow_rate, 2)],

            ["Direction", "Downward Flow Rate", round(downward_flow_rate, 2)],

            ["Direction", "Dominant Direction", results["dominant_direction"]],

            ["Direction", "Traffic Difference", results["traffic_difference"]],


            ["Vehicle Count", "Cars", vehicle_data["car"]],

            ["Vehicle Count", "Trucks", vehicle_data["truck"]],

            ["Vehicle Count", "Buses", vehicle_data["bus"]],

            ["Vehicle Count", "Motorcycles", vehicle_data["motorcycle"]],


            ["Vehicle Percentage", "Cars (%)", percentage_data["car"]],

            ["Vehicle Percentage", "Trucks (%)", percentage_data["truck"]],

            ["Vehicle Percentage", "Buses (%)", percentage_data["bus"]],

            ["Vehicle Percentage", "Motorcycles (%)", percentage_data["motorcycle"]],


            ["Upward Vehicle Count", "Cars", upward_data["car"]],

            ["Upward Vehicle Count", "Trucks", upward_data["truck"]],

            ["Upward Vehicle Count", "Buses", upward_data["bus"]],

            ["Upward Vehicle Count", "Motorcycles", upward_data["motorcycle"]],


            ["Downward Vehicle Count", "Cars", downward_data["car"]],

            ["Downward Vehicle Count", "Trucks", downward_data["truck"]],

            ["Downward Vehicle Count", "Buses", downward_data["bus"]],

            ["Downward Vehicle Count", "Motorcycles", downward_data["motorcycle"]],


            ["Traffic Insight", "Most Common Vehicle", results["most_common_vehicle"]],

            ["Traffic Insight", "Most Common Vehicle Count", results["most_common_count"]],

            ["Traffic Insight", "Most Common Vehicle Share (%)", results["most_common_percentage"]]

        ], columns=["Category", "Metric", "Value"])


        # Convert report to CSV

        csv_report = report_data.to_csv(
            index=False
        ).encode("utf-8-sig")


        st.download_button(
            label="⬇️ Download Traffic Analytics Report",
            data=csv_report,
            file_name="traffic_analytics_report.csv",
            mime="text/csv"
        )
